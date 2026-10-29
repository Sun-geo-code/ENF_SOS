"""缓存交叉验证矩阵，CPU/GPU 同时拟合不同折，直接读取早停验证 RMSE。"""
from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import time

import numpy as np
import optuna
import xgboost as xgb


LOG = logging.getLogger('SOS_XGBoost')
CPU_FOLDS = 2  # 最大两折；大折相近时只用一折 CPU，避免 CPU 成为尾部瓶颈。
CPU_THREADS = 8
MATRIX_THREADS = 16


def execution_info(config):
    return {'engine': 'cached QuantileDMatrix + native xgb.train',
            'max_cpu_parallel_folds': CPU_FOLDS if config.device.startswith('cuda') else 0,
            'cpu_threads': CPU_THREADS, 'gpu_host_threads': config.n_jobs,
            'matrix_loading_threads': MATRIX_THREADS,
            'score': 'Native validation RMSE at best early-stopping iteration',
            'trial_pruning': 'Median pruning after comparable completed GPU folds; best trial has all folds',
            'note': 'CPU/GPU hist and subsampling can differ numerically; device of each fold is recorded. Final model uses the configured device.'}


class RoundProgress(xgb.callback.TrainingCallback):
    def __init__(self, trial, fold, device):
        self.trial, self.fold, self.device = trial, fold, device

    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % 500 == 0:
            LOG.info('trial %s fold %s [%s] round %s validation RMSE %.3f',
                     self.trial, self.fold, self.device, epoch + 1,
                     evals_log['validation_0']['rmse'][-1])
        return False


class CachedCrossValidation:
    def __init__(self, samples, wi, folds, config, make_frame):
        self.config = config
        self.prepared = []
        self.executor = None
        started = time.perf_counter()
        for k, (train, validation) in enumerate(folds):
            t = time.perf_counter()
            xt, xv = make_frame(samples, wi, train), make_frame(samples, wi, validation)
            unseen = {name: sorted(set(np.unique(xv[name].cat.codes)) - set(np.unique(xt[name].cat.codes)))
                      for name in samples.schema['categories']}
            # 将缺少的内部编码映射回原始年龄组/IGBP 编号用于报告。
            unseen = {name: [samples.schema['categories'][name][code] for code in codes if code >= 0]
                      for name, codes in unseen.items()}
            dt = xgb.QuantileDMatrix(xt, label=samples.target[train], enable_categorical=True,
                                    nthread=MATRIX_THREADS, max_bin=256)
            dv = xgb.QuantileDMatrix(xv, label=samples.target[validation], enable_categorical=True,
                                    nthread=MATRIX_THREADS, max_bin=256, ref=dt)
            self.prepared.append({'train': dt, 'validation': dv, 'unseen': unseen,
                                  'n_train': len(train), 'n_validation': len(validation),
                                  'prepare_seconds': time.perf_counter() - t})
            LOG.info('缓存 fold %s: train=%s validation=%s, %.2f s', k, len(train), len(validation),
                     self.prepared[-1]['prepare_seconds'])
            del xt, xv
        self.prepare_seconds = time.perf_counter() - started
        use_cpu = config.device.startswith('cuda') and CPU_FOLDS > 0
        self.cpu_indices = []
        if use_cpu:
            ordered = sorted(range(len(folds)), key=lambda k: self.prepared[k]['n_train'] + self.prepared[k]['n_validation'])
            work = [d['n_train'] + d['n_validation'] for d in self.prepared]
            for k in ordered[:min(CPU_FOLDS, len(folds)-1)]:
                candidate = self.cpu_indices + [k]
                # 基准 CPU 约为 GPU 两倍耗时。较小折不超过总量30%，其余 GPU 工作可覆盖 CPU。
                if not self.cpu_indices or sum(work[j] for j in candidate) <= .30 * sum(work):
                    self.cpu_indices = candidate
        if self.cpu_indices:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='SOS_CPU_fold')
        LOG.info('折缓存完成，CPU folds=%s，GPU folds=%s，准备耗时 %.2f s',
                 self.cpu_indices, [k for k in range(len(folds)) if k not in self.cpu_indices], self.prepare_seconds)

    def fit(self, k, params, trial_number, device, threads):
        data = self.prepared[k]
        native = {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
                  'max_bin': 256, 'seed': self.config.seed, 'device': device, 'nthread': threads, **params}
        started = time.perf_counter()
        booster = xgb.train(native, data['train'], num_boost_round=self.config.max_boost_rounds,
                            evals=[(data['validation'], 'validation_0')], verbose_eval=False,
                            callbacks=[xgb.callback.EarlyStopping(
                                rounds=self.config.early_stopping_rounds, metric_name='rmse',
                                data_name='validation_0', save_best=True),
                                RoundProgress(trial_number, k, device)])
        result = {'rmse': float(booster.best_score), 'best_rounds': int(booster.best_iteration + 1),
                  'unseen_validation_categories': data['unseen'], 'device': device,
                  'n_threads': threads, 'fit_seconds': time.perf_counter() - started}
        del booster
        LOG.info('trial %s fold %s [%s]: RMSE %.3f d, best_rounds %s, %.2f s',
                 trial_number, k, device, result['rmse'], result['best_rounds'], result['fit_seconds'])
        return result

    def _cpu_chain(self, params, trial):
        return {k: self.fit(k, params, trial, 'cpu', CPU_THREADS) for k in self.cpu_indices}

    def evaluate(self, params, trial_number, trial=None):
        results = [None] * len(self.prepared)
        future = self.executor.submit(self._cpu_chain, params, trial_number) if self.executor else None
        sequential_scores = []
        try:
            for k in range(len(self.prepared)):
                if k not in self.cpu_indices:
                    results[k] = self.fit(k, params, trial_number, self.config.device, self.config.n_jobs)
                    sequential_scores.append(results[k]['rmse'])
                    if trial is not None:
                        trial.report(float(np.mean(sequential_scores)), step=len(sequential_scores)-1)
                        if trial.should_prune():
                            LOG.info('trial %s: comparable-fold median pruning after %d sequential folds',
                                     trial_number, len(sequential_scores))
                            raise optuna.TrialPruned()
        finally:
            # Never leave a CPU fold running into the next trial or beyond close().
            if future:
                for k, result in future.result().items():
                    results[k] = result
        return results

    def close(self):
        if self.executor:
            self.executor.shutdown(wait=True)
        self.prepared.clear()
        gc.collect()
