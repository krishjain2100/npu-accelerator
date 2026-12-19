#!/usr/bin/env python3
"""Independent integer reference for the exported LeNet ROMs and RTL demo."""
from pathlib import Path
import argparse
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROM = ROOT / "mem/lenet/trained/p8_k5"
P = 8
FACTORS = {'c1': 5, 'c2': 5, 'c3': 5}
# right shifts of Conv1, Conv2, Conv3 and FC1; install_weights.py keeps them current
SHIFTS = (6, 9, 9, 9)


def signed(value, bits):
    return value-(1<<bits) if value & (1<<(bits-1)) else value


def unpack_rows(path, lanes, bits):
    return [[signed((int(line,16)>>(lane*bits)) & ((1<<bits)-1),bits)
             for lane in range(lanes)] for line in path.read_text().splitlines()]


def layer(name, in_dim, out_dim, kernel=0, in_channels=0):
    kpar = FACTORS.get(name, 1)
    groups=(out_dim+P-1)//P
    lanes=(out_dim+groups-1)//groups
    wrows=unpack_rows(ROM/f"tb_{name}_weights.hex",lanes*kpar,8)
    brows=unpack_rows(ROM/f"tb_{name}_bias.hex",lanes,32)
    bias=np.array([brows[oc//lanes][oc%lanes] for oc in range(out_dim)],dtype=np.int64)
    weights=np.zeros((in_dim,out_dim),dtype=np.int64)
    if kernel:
        terms=kernel*in_channels
        chunks=(terms+kpar-1)//kpar
        for oc in range(out_dim):
            group,lane=divmod(oc,lanes)
            for ky in range(kernel):
                for chunk in range(chunks):
                    row=wrows[(group*kernel+ky)*chunks+chunk]
                    for t in range(kpar):
                        term=chunk*kpar+t
                        if term<terms:
                            weights[ky*terms+term,oc]=row[t*lanes+lane]
    else:
        for oc in range(out_dim):
            group,lane=divmod(oc,lanes)
            for term in range(in_dim):
                weights[term,oc]=wrows[group*in_dim+term][lane]
    return weights,bias


def conv(inp, in_channels, out_channels, kernel, name, shift):
    weights,bias=layer(name,kernel*kernel*in_channels,out_channels,kernel,in_channels)
    windows=np.lib.stride_tricks.sliding_window_view(inp,(kernel,kernel),axis=(0,1))
    windows=windows.transpose(0,1,3,4,2)
    h,w=windows.shape[:2]
    raw=windows.reshape(h*w,-1).astype(np.int64) @ weights+bias
    if shift:
        raw=(raw+(1<<(shift-1))) >> shift
    return np.clip(raw.reshape(h,w,out_channels),0,127)


def pool(inp):
    h,w,c=inp.shape
    return inp.reshape(h//2,2,w//2,2,c).max(axis=(1,3))


def reference(image_id):
    rows=unpack_rows(ROOT/f"mem/lenet/tb_custom_input{image_id}.hex",P,8)
    flat=np.array(rows,dtype=np.int64).reshape(-1)[:1024]
    x=flat.reshape(32,32,1)
    x=pool(conv(x,1,6,5,"c1",SHIFTS[0]))
    x=pool(conv(x,6,16,5,"c2",SHIFTS[1]))
    x=conv(x,16,120,5,"c3",SHIFTS[2]).reshape(120)
    w,b=layer("fc1",120,84)
    raw=x@w+b
    if SHIFTS[3]:
        raw=(raw+(1<<(SHIFTS[3]-1))) >> SHIFTS[3]
    x=np.clip(raw,0,127)
    w,b=layer("fc2",84,10)
    return (x@w+b).tolist()


def main():
    global ROM
    ap=argparse.ArgumentParser()
    ap.add_argument("log",type=Path)
    ap.add_argument("--images",type=int,default=1)
    ap.add_argument("--rom-dir",type=Path,default=ROM)
    for layer_name in FACTORS:
        ap.add_argument(f"--{layer_name}-kpar",type=int,default=5)
    args=ap.parse_args()
    if args.images < 1: ap.error("--images must be positive")
    ROM=args.rom_dir
    FACTORS.update({name: getattr(args, name+'_kpar') for name in FACTORS})
    if min(FACTORS.values()) < 1: ap.error("reduction factors must be positive")
    text=args.log.read_text()
    matches=re.findall(r"^RESULT image=(\d+) class=(\d+) logit=(-?\d+)$",text,re.M)
    if len(matches)!=10*args.images:
        raise SystemExit(f"expected {10*args.images} RTL logits, found {len(matches)}")
    for image_id in range(args.images):
        rtl=[None]*10
        for img,cls,value in matches:
            if int(img)==image_id:
                if rtl[int(cls)] is not None:
                    raise SystemExit(f"duplicate image {image_id} class {cls}")
                rtl[int(cls)]=int(value)
        expected=reference(image_id)
        if rtl!=expected:
            raise SystemExit(f"image {image_id} RTL/independent integer reference mismatch:\nRTL {rtl}\nPython {expected}")
        pred=max(range(10),key=rtl.__getitem__)
        match=re.search(rf"^PRED image={image_id} class=(\d+) done_tick=(\d+)$",text,re.M)
        if not match or int(match.group(1))!=pred:
            raise SystemExit(f"image {image_id}: RTL prediction does not match logit argmax")
        print(f"Image {image_id+1}: RTL logits (checked against exported INT8 ROMs):")
        for cls,value in enumerate(rtl):
            print(f"  {cls}: {value}")
        print(f"  Predicted digit: {pred}")
    first=re.search(r"^CYCLES first_latency=(\d+)$",text,re.M)
    if not first:
        raise SystemExit("missing first-image latency")
    first_latency=int(first.group(1))
    print(f"First-image latency: {first_latency:,} cycles")
    if args.images>2:
        ticks=[int(re.search(rf"^PRED image={i} class=\d+ done_tick=(\d+)$",text,re.M).group(1)) for i in range(args.images)]
        gaps=[b-a for a,b in zip(ticks,ticks[1:])]
        print(f"Stream: {args.images} checked images; completion spacing min/mean/max = {min(gaps)}/{sum(gaps)/len(gaps):.2f}/{max(gaps)} cycles")
    if args.images==2:
        second=re.search(r"^CYCLES second_done_from_first_start=(\d+) completion_spacing=(\d+) cross_overlap=(\d+)$",text,re.M)
        if not second:
            raise SystemExit("missing second-image cycle counts")
        both, spacing, overlap=map(int,second.groups())
        if overlap<=0 or both!=first_latency+spacing:
            raise SystemExit("invalid two-image pipeline counters")
        serial_current=2*first_latency
        old_serial=2*13066  # P=8, K_PAR=5, pre-pipeline benchmark
        print(f"Both images complete: {both:,} cycles after image 1 start")
        print(f"Completion spacing: {spacing:,} cycles; cross-image overlap: {overlap:,} cycles")
        print(f"Sequential current design: {serial_current:,} cycles; saved {serial_current-both:,} ({(serial_current-both)/serial_current:.1%})")
        if all(k==5 for k in FACTORS.values()):
            print(f"Sequential pre-pipeline baseline: {old_serial:,} cycles; saved {old_serial-both:,} ({(old_serial-both)/old_serial:.1%})")


if __name__=="__main__":
    main()
