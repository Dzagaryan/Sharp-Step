"""Count actual Conv2d output multiply-accumulates, apart from the measured CPU pipeline."""
import sys
import torch
from paths import HERE,BASE,save_json,five_impl
sys.path.insert(0,str(BASE/'fast-restoration'))
from fast import FastRestore

def count(model,run):
    values=[];handles=[]
    def record(m,inputs,out):
        values.append(out.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1])
    for m in model.modules():
        if isinstance(m,torch.nn.Conv2d):handles.append(m.register_forward_hook(record))
    with torch.inference_mode():run()
    for h in handles:h.remove()
    return int(sum(values))

def main():
    torch.set_num_threads(1)
    small=FastRestore().eval();tiler=five_impl();deep=tiler.bench.FiveFrames(False).eval()
    v=torch.zeros(1,5,3,40,40);g=torch.ones(1,5,1,40,40);m=torch.tensor([[50.,20.]])
    compact_patch=count(small,lambda:small(torch.zeros(1,11,40,40),m,'video'))
    deep_patch=count(deep,lambda:deep(v,g))
    one=count(deep.first,lambda:deep.first(v[:,:3],g[:,:3]))
    two=count(deep.second,lambda:deep.second(v[:,:3],g[:,:3]))
    assert deep_patch==3*one+two
    compact_full=count(small,lambda:small(torch.zeros(1,11,216,384),m,'video'))
    save_json(HERE/'architecture-cost.json',dict(patch=40,kept=24,compact_params=sum(p.numel() for p in small.parameters()),five_params=sum(p.numel() for p in deep.parameters()),
        compact_train_patch_forward_conv_MAC=compact_patch,five_train_patch_forward_conv_MAC=deep_patch,training_forward_MAC_ratio=deep_patch/compact_patch,
        compact_fullframe_forward_conv_MAC=compact_full,five_warm_fullframe_forward_conv_MAC=144*(one+two),fullframe_conv_MAC_ratio=144*(one+two)/compact_full,
        common_presentations=28800,scope='Conv2d only; excludes backward, normalization, demosaic, DIS and transport; separate whole-operator wall times are required.'))
if __name__=='__main__':main()
