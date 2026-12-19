"""LeNet-5: conv5x5(6), pool2, conv5x5(16), pool2, conv5x5(120), FC84, FC10.
ROM unpacking and integer convolution are copied from validate_lenet_image.py.
P and FACTORS describe each configuration's physical ROM layout.
"""
import numpy as np
P=8
FACTORS={'c1':5,'c2':8,'c3':3}
ROM=None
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

def forward(x):
    shifts=SHIFTS
    p1=pool(conv(x,1,6,5,'c1',shifts[0]))
    p2=pool(conv(p1,6,16,5,'c2',shifts[1]))
    c3=conv(p2,16,120,5,'c3',shifts[2]).reshape(120)
    w,b=layer('fc1',120,84)
    raw=c3@w+b
    f1=np.clip((raw+(1<<(shifts[3]-1)))>>shifts[3] if shifts[3] else raw,0,127)
    w,b=layer('fc2',84,10)
    return p1,p2,c3,f1,f1@w+b

def packed_map(path, h, w, c):
    from memory import read
    groups=(c+P-1)//P
    lanes=(c+groups-1)//groups
    raw=read(path,lanes).reshape(-1,h,w,groups*lanes)
    return raw[:,:,:,:c]
