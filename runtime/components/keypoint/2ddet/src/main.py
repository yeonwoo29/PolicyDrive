from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths

import glob
import json
import os
import re

import torch
import torch.utils.data
from opts import opts
from models.model import create_model, load_model, save_model
from models.data_parallel import DataParallel
from logger import Logger
from datasets.dataset_factory import get_dataset
from trains.train_factory import train_factory


def _training_state_path(save_dir):
  return os.path.join(save_dir, 'training_state.json')


def _load_training_state(save_dir, metric):
  state_path = _training_state_path(save_dir)
  if os.path.exists(state_path):
    with open(state_path, 'r') as handle:
      return json.load(handle)

  log_dirs = sorted(glob.glob(os.path.join(save_dir, 'logs_*')))
  if not log_dirs:
    return None
  log_path = os.path.join(log_dirs[-1], 'log.txt')
  if not os.path.exists(log_path):
    return None

  pattern = re.compile(
    r'\b{}\s+([0-9.eE+-]+)'.format(re.escape(metric)))
  records = []
  with open(log_path, 'r') as handle:
    for line in handle:
      epoch_match = re.search(r'epoch:\s*(\d+)', line)
      if epoch_match is None:
        continue
      metric_values = pattern.findall(line)
      if len(metric_values) < 2:
        continue
      epoch = int(epoch_match.group(1))
      train_metric = float(metric_values[0])
      val_metric = float(metric_values[1])
      records.append({
        'epoch': epoch,
        'train_metric': train_metric,
        'val_metric': val_metric
      })
  if not records:
    return None

  best_record = min(records, key=lambda item: item['val_metric'])
  return {
    'best_metric': best_record['val_metric'],
    'best_epoch': best_record['epoch'],
    'epochs_since_improve': records[-1]['epoch'] - best_record['epoch'],
    'last_epoch': records[-1]['epoch'],
    'history': records
  }


def _save_training_state(save_dir, payload):
  with open(_training_state_path(save_dir), 'w') as handle:
    json.dump(payload, handle, indent=2)


def main(opt):
  torch.manual_seed(opt.seed)
  torch.backends.cudnn.benchmark = not opt.not_cuda_benchmark and not opt.test
  Dataset = get_dataset(opt.dataset, opt.task)
  opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
  print(opt)

  logger = Logger(opt)

  os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
  opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')
  
  print('Creating model...')
  model = create_model(
    opt.arch, opt.heads, opt.head_conv, pretrained=(opt.load_model == ''))
  optimizer = torch.optim.Adam(model.parameters(), opt.lr)
  start_epoch = 0
  if opt.load_model != '':
    model, optimizer, start_epoch = load_model(
      model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)

  Trainer = train_factory[opt.task]
  trainer = Trainer(opt, model, optimizer)
  trainer.set_device(opt.gpus, opt.chunk_sizes, opt.device)

  print('Setting up data...')
  val_loader = torch.utils.data.DataLoader(
      Dataset(opt, 'val'), 
      batch_size=1, 
      shuffle=False,
      num_workers=0,
      pin_memory=True
  )

  if opt.test:
    _, preds = trainer.val(0, val_loader)
    val_loader.dataset.run_eval(preds, opt.save_dir)
    return

  train_loader = torch.utils.data.DataLoader(
      Dataset(opt, 'train'), 
      batch_size=opt.batch_size, 
      shuffle=True,
      num_workers=opt.num_workers,
      pin_memory=True,
      drop_last=True
  )

  print('Starting training...')
  best = 1e10
  best_epoch = 0
  epochs_since_improve = 0
  history = []
  if start_epoch > 0:
    state = _load_training_state(opt.save_dir, opt.metric)
    if state is not None:
      best = float(state.get('best_metric', best))
      best_epoch = int(state.get('best_epoch', best_epoch))
      epochs_since_improve = int(state.get('epochs_since_improve', epochs_since_improve))
      history = state.get('history', [])
      print('Resumed training state: best {} at epoch {}, epochs_since_improve {}'.format(
        best, best_epoch, epochs_since_improve))
  for epoch in range(start_epoch + 1, opt.num_epochs + 1):
    mark = epoch if opt.save_all else 'last'
    log_dict_train, _ = trainer.train(epoch, train_loader)
    logger.write('epoch: {} |'.format(epoch))
    for k, v in log_dict_train.items():
      logger.scalar_summary('train_{}'.format(k), v, epoch)
      logger.write('{} {:8f} | '.format(k, v))
    should_stop = False
    if opt.val_intervals > 0 and epoch % opt.val_intervals == 0:
      with torch.no_grad():
        log_dict_val, preds = trainer.val(epoch, val_loader)
      for k, v in log_dict_val.items():
        logger.scalar_summary('val_{}'.format(k), v, epoch)
        logger.write('{} {:8f} | '.format(k, v))
      current_metric = float(log_dict_val[opt.metric])
      improved = current_metric < (best - opt.early_stop_min_delta)
      if improved:
        prev_best = best
        best = current_metric
        best_epoch = epoch
        epochs_since_improve = 0
        best_path = os.path.join(opt.save_dir, 'model_best.pth')
        save_model(best_path, epoch, model)
        if prev_best >= 1e9:
          print('[best] epoch {} val_{} {:.6f} saved to {}'.format(
            epoch, opt.metric, current_metric, best_path))
        else:
          print('[best] epoch {} val_{} {:.6f} improved from {:.6f}; saved to {}'.format(
            epoch, opt.metric, current_metric, prev_best, best_path))
      else:
        epochs_since_improve += 1
        print('[val] epoch {} val_{} {:.6f}; best {:.6f} @ epoch {} '
              '(no improvement, patience {}/{})'.format(
                epoch, opt.metric, current_metric, best, best_epoch,
                epochs_since_improve, opt.early_stop_patience))
      history.append({
        'epoch': epoch,
        'train_metric': float(log_dict_train.get(opt.metric, 0.0)),
        'val_metric': current_metric
      })
      if opt.early_stop_patience >= 0 and epochs_since_improve >= opt.early_stop_patience:
        should_stop = True
        logger.write('early_stop_patience {} reached at epoch {} | '.format(
          opt.early_stop_patience, epoch))
    save_model(os.path.join(opt.save_dir, 'model_last.pth'), 
               epoch, model, optimizer)
    if opt.save_all:
      save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(mark)), 
                 epoch, model, optimizer)
    _save_training_state(opt.save_dir, {
      'metric': opt.metric,
      'best_metric': best,
      'best_epoch': best_epoch,
      'epochs_since_improve': epochs_since_improve,
      'last_epoch': epoch,
      'early_stop_patience': opt.early_stop_patience,
      'early_stop_min_delta': opt.early_stop_min_delta,
      'history': history
    })
    logger.write('\n')
    if epoch in opt.lr_step:
      save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)), 
                 epoch, model, optimizer)
      lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
      print('Drop LR to', lr)
      for param_group in optimizer.param_groups:
          param_group['lr'] = lr
    if should_stop:
      print('Early stopping triggered at epoch {}'.format(epoch))
      break
  logger.close()

if __name__ == '__main__':
  opt = opts().parse()
  main(opt)
