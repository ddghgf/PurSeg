import os
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.batchnorm import _BatchNorm
import torch.nn.init as initer
import torch.nn.functional as F
from torch.utils.data import Sampler
import torch.distributed as dist

def evaluate_metric(pred_label, gt_label, label2class, test_classes, ignore_index=255):









    NUM_CLASS = len(test_classes)
    test_classes = {c:i for i, c in enumerate(test_classes)}

    union_classes = torch.tensor([0 for _ in range(NUM_CLASS)], device='cuda')
    intersec_classes = torch.tensor([0 for _ in range(NUM_CLASS)], device='cuda')
    target_classes = torch.tensor([0 for _ in range(NUM_CLASS)], device='cuda')
    intersection, union, target = intersectionAndUnionGPU(pred_label, gt_label, len(label2class)+1, ignore_index)
    for i in range(1, len(intersection)):
        class_idx = test_classes[label2class[i-1]]
        intersec_classes[class_idx] += intersection[i]
        union_classes[class_idx] += union[i]
        target_classes[class_idx] += target[i]

    return intersec_classes, union_classes, target_classes


def load_pretrain_checkpoint(model, pretrain_checkpoint_path, gpu):

    model_dict = model.state_dict()
    if pretrain_checkpoint_path is not None:
        print('Load encoder module from pretrained checkpoint...')
        if isinstance(gpu, list):
            assert len(gpu) == 1
            gpu = gpu[0]
        pretrained_dict = torch.load(os.path.join(pretrain_checkpoint_path, 'model', 'model_best.pth'), map_location={'cuda:0':'cuda:%d'%gpu})['state_dict']

        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            pretrained_dict = {k.replace('module.', 'module.encoder.'): v for k, v in pretrained_dict.items()}
        else:
            pretrained_dict = {k.replace('module.', 'encoder.'): v for k, v in pretrained_dict.items()}


        assert set(pretrained_dict.keys()).issubset(set(model_dict.keys())) and len(pretrained_dict.keys()) > 40
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    else:
        raise ValueError('Pretrained checkpoint must be given.')

    return model

def load_pretrain_bakcbone(model, pretrain_checkpoint_path):

    model_dict = model.state_dict()
    print('Load backbone module from pretrained checkpoint...')
    gpu = torch.cuda.current_device()
    if pretrain_checkpoint_path.endswith('.pth'):
        import pdb; pdb.set_trace()
        pretrained_dict = torch.load(pretrain_checkpoint_path, map_location={'cuda:0':'cuda:%d'%gpu})['state_dict']
    else:
        pretrained_dict = torch.load(os.path.join(pretrain_checkpoint_path, 'model', 'model_best.pth'), map_location={'cuda:0':'cuda:%d'%gpu})['state_dict']

    print(gpu)
    pretrained_dict = {k.replace('module.', ''): v for k, v in pretrained_dict.items() if 'classifier' not in k}

    assert set(pretrained_dict.keys()).issubset(set(model_dict.keys())) and len(pretrained_dict.keys()) == len(model_dict.keys())
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    return model


class DistributedEvalSampler(Sampler):




















































    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=False, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0


        self.total_size = len(self.dataset)
        indices = list(range(self.total_size))
        indices = indices[self.rank:self.total_size:self.num_replicas]
        self.num_samples = len(indices)

        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        if self.shuffle:

            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))







        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):








        self.epoch = epoch

class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def step_learning_rate(optimizer, base_lr, epoch, step_epoch, multiplier=0.1, clip=1e-6):

    lr = max(base_lr * (multiplier ** (epoch // step_epoch)), clip)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def poly_learning_rate(optimizer, base_lr, curr_iter, max_iter, power=0.9):

    lr = base_lr * (1 - float(curr_iter) / max_iter) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def intersectionAndUnion(output, target, K, ignore_index=255):

    assert (output.ndim in [1, 2, 3])
    assert output.shape == target.shape
    output = output.reshape(output.size).copy()
    target = target.reshape(target.size)
    output[np.where(target == ignore_index)[0]] = ignore_index
    intersection = output[np.where(output == target)[0]]
    area_intersection, _ = np.histogram(intersection, bins=np.arange(K+1))
    area_output, _ = np.histogram(output, bins=np.arange(K+1))
    area_target, _ = np.histogram(target, bins=np.arange(K+1))
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


def intersectionAndUnionGPU(output, target, K, ignore_index=255):


    assert (output.dim() in [1, 2, 3])
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection, bins=K, min=0, max=K-1)
    area_output = torch.histc(output, bins=K, min=0, max=K-1)
    area_target = torch.histc(target, bins=K, min=0, max=K-1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


def check_mkdir(dir_name):
    if not os.path.exists(dir_name):
        os.mkdir(dir_name)


def check_makedirs(dir_name):
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)


def init_weights(model, conv='kaiming', batchnorm='normal', linear='kaiming', lstm='kaiming'):







    for m in model.modules():
        if isinstance(m, (_ConvNd)):
            if conv == 'kaiming':
                initer.kaiming_normal_(m.weight)
            elif conv == 'xavier':
                initer.xavier_normal_(m.weight)
            else:
                raise ValueError("init type of conv error.\n")
            if m.bias is not None:
                initer.constant_(m.bias, 0)

        elif isinstance(m, _BatchNorm):
            if batchnorm == 'normal':
                initer.normal_(m.weight, 1.0, 0.02)
            elif batchnorm == 'constant':
                initer.constant_(m.weight, 1.0)
            else:
                raise ValueError("init type of batchnorm error.\n")
            initer.constant_(m.bias, 0.0)

        elif isinstance(m, nn.Linear):
            if linear == 'kaiming':
                initer.kaiming_normal_(m.weight)
            elif linear == 'xavier':
                initer.xavier_normal_(m.weight)
            else:
                raise ValueError("init type of linear error.\n")
            if m.bias is not None:
                initer.constant_(m.bias, 0)

        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight' in name:
                    if lstm == 'kaiming':
                        initer.kaiming_normal_(param)
                    elif lstm == 'xavier':
                        initer.xavier_normal_(param)
                    else:
                        raise ValueError("init type of lstm error.\n")
                elif 'bias' in name:
                    initer.constant_(param, 0)


def convert_to_syncbn(model):
    def recursive_set(cur_module, name, module):
        if len(name.split('.')) > 1:
            recursive_set(getattr(cur_module, name[:name.find('.')]), name[name.find('.')+1:], module)
        else:
            setattr(cur_module, name, module)
    from lib.sync_bn import SynchronizedBatchNorm1d, SynchronizedBatchNorm2d, SynchronizedBatchNorm3d
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            recursive_set(model, name, SynchronizedBatchNorm1d(m.num_features, m.eps, m.momentum, m.affine))
        elif isinstance(m, nn.BatchNorm2d):
            recursive_set(model, name, SynchronizedBatchNorm2d(m.num_features, m.eps, m.momentum, m.affine))
        elif isinstance(m, nn.BatchNorm3d):
            recursive_set(model, name, SynchronizedBatchNorm3d(m.num_features, m.eps, m.momentum, m.affine))


def colorize(gray, palette):

    color = Image.fromarray(gray.astype(np.uint8)).convert('P')
    color.putpalette(palette)
    return color


def find_free_port():
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()

    return port


def memory_use():
    BYTES_IN_GB = 1024 ** 3
    return 'ALLOCATED: {:>6.3f} ({:>6.3f})  CACHED: {:>6.3f} ({:>6.3f})'.format(
        torch.cuda.memory_allocated() / BYTES_IN_GB,
        torch.cuda.max_memory_allocated() / BYTES_IN_GB,
        torch.cuda.memory_reserved() / BYTES_IN_GB,
        torch.cuda.max_memory_reserved() / BYTES_IN_GB,
    )


def smooth_loss(output, target, eps=0.1):
    w = torch.zeros_like(output).scatter(1, target.unsqueeze(1), 1)
    w = w * (1 - eps) + (1 - w) * eps / (output.shape[1] - 1)
    log_prob = F.log_softmax(output, dim=1)
    loss = (-w * log_prob).sum(dim=1).mean()
    return loss
