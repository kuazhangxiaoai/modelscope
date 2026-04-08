import os

from datasets import load_dataset
from modelscope.msdatasets import MsDataset
from modelscope.metainfo import Trainers, Preprocessors
from modelscope.utils.constant import ModelFile, Tasks
from modelscope.trainers import build_trainer

tmp_dir = "./run"

#train_dataset = MsDataset.load('GeoGLUE', subset_name='GeoEAG', split='train', namespace='damo')
#dev_dataset = MsDataset.load('GeoGLUE', subset_name='GeoEAG', split='validation', namespace='damo')
local_train = '/media/yanggang/847C02507C023D84/nlpdata/Custom/train.json'
local_test = '/media/yanggang/847C02507C023D84/nlpdata/Custom/dev.json'
train_dataset = MsDataset.load('json', data_files={'train': [local_train]})
dev_dataset = MsDataset.load('json', data_files={'validation': [local_test]})

def cfg_modify_fn(cfg):
    cfg.task = Tasks.sentence_similarity
    cfg['preprocessor'] = {'type': Preprocessors.sen_sim_tokenizer}

    cfg.train.dataloader.batch_size_per_gpu = 1
    cfg.evaluation.dataloader.batch_size_per_gpu = 1
    cfg.train.optimizer.lr = 2e-5
    cfg.train.max_epochs = 15

    cfg['dataset'] = {
        'train': {
            'labels': ['not_match', 'street_match','comunity_match', 'exact_match'],
            'first_sequence': 'sentence1',
            'second_sequence': 'sentence2',
            'label': 'label',
            'sequence_length': 128
        }
    }
    cfg['evaluation']['metrics'] = "seq-cls-metric"
    cfg.train.hooks = [
    {
        'type': 'CheckpointHook',
        'interval': 1
    },
    {
        'type': 'TextLoggerHook',
        'interval': 100
    }, {
        'type': 'IterTimerHook'
    }, {
        'type': 'EvaluationHook',
        'by_epoch': True
    }]
    cfg.train.lr_scheduler.total_iters = int(len(train_dataset) / 32) * cfg.train.max_epochs
    return cfg

def fine_tune(model_id, train_dataset, eval_dataset, name=Trainers.nlp_text_ranking_trainer, cfg_modify_fn=None, **kwargs):
    kwargs = dict(
        model=model_id,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        work_dir=tmp_dir,
        cfg_modify_fn=cfg_modify_fn,
        **kwargs
    )
    os.environ['LOCAL_RANK'] = '0'
    trainer = build_trainer(name=name, default_args=kwargs)
    trainer.train()
    result_files = os.listdir(tmp_dir)


def main():
    fine_tune(
        model_id='weights/mgeo_backbone_chinese_base',
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        name='nlp-base-trainer',
        cfg_modify_fn=cfg_modify_fn
    )
    output_dir = os.path.join(tmp_dir, ModelFile.TRAIN_OUTPUT_DIR)
    print(f'model is saved to {output_dir}')



if __name__ == '__main__':
    main()