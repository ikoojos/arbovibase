"""Command line: the weekly batch pipeline and model management.

    arbovibase ingest   --disease dengue                 # raw SINAN files -> validated store
    arbovibase train    --disease dengue --kind lightgbm # train and activate a model
    arbovibase forecast --disease dengue [--cutoff 2024-03-10]
    arbovibase weekly   --disease dengue                 # ingest + forecast (cron / scheduler)
    arbovibase models   --disease dengue                 # list registered models
"""
import argparse
import json

from . import config, forecast
from .models import registry, train as T
from .pipeline import ingest as I, store as S


def main(argv=None):
    p = argparse.ArgumentParser(prog='arbovibase')
    p.add_argument('command', choices=['ingest', 'train', 'forecast', 'weekly', 'models'])
    p.add_argument('--disease', default=None)
    p.add_argument('--kind', default='ma4', choices=sorted(T.KINDS))
    p.add_argument('--cutoff', default=None, help='data cutoff (forecast) or first week not used (train)')
    p.add_argument('--train-features', default='rt', choices=['rt', 'fin'])
    p.add_argument('--skip1', action='store_true')
    p.add_argument('--history-from', default=None)
    p.add_argument('--params', default=None, help='JSON of model attributes, e.g. {"n_iter": 400}')
    p.add_argument('--no-activate', action='store_true')
    a = p.parse_args(argv)
    s = config.load()
    for disease in ([a.disease] if a.disease else s.diseases):
        if a.command in ('ingest', 'weekly'):
            dq = I.ingest(disease, s.path('raw_dir'), s.path('store_dir'))
            print(f'{disease}: data quality {dq.status}')
        if a.command == 'train':
            V, weeks, muns = S.cube(disease, s.path('store_dir'))
            model, meta = T.train(V, weeks, muns, a.kind, a.cutoff, a.train_features, a.skip1, a.history_from,
                                  json.loads(a.params) if a.params else None)
            print(registry.save(model, meta, s.path('model_dir'), disease, activate=not a.no_activate))
        if a.command in ('forecast', 'weekly'):
            forecast.run(disease, s, a.cutoff)
        if a.command == 'models':
            for m in registry.list_models(s.path('model_dir'), disease):
                print(('* ' if m['active'] else '  ') + f"{m['name']}-{m['version']} trained until "
                      f"{m['trained_until']} holdout MAE {m['holdout_mae']:.4f}")


if __name__ == '__main__':
    main()
