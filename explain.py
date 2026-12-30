"""Score one image with the groundnut ensemble and explain its winning class."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image
from skimage.segmentation import slic
from estimator import train, importance
from mask_design import make_masks


def fixed_segments(image):
    labels = slic(image, n_segments=40, compactness=10, start_label=0, channel_axis=-1)
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.reshape(image.shape[:2])
    if labels.max()+1 < 9:
        y,x = np.indices(labels.shape)
        return ((y*7//224)*7+x*7//224).astype(np.int16)
    return labels.astype(np.int16)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--weights",type=Path,default=Path("frozen_ensemble"))
    parser.add_argument("--out",type=Path,default=Path("outputs"))
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--device",choices=["cpu","cuda"])
    parser.add_argument("--predict-only",action="store_true")
    parser.add_argument("--compare",action="store_true",help="Score the full validation panel across five seeds")
    args=parser.parse_args()
    if args.compare and args.predict_only: parser.error("Use either --compare or --predict-only")
    if args.batch<1: parser.error("batch size must be positive")
    if not __debug__: parser.error("Run without -O to preserve the mask and model checks.")
    if not (args.weights/"run_signature.txt").is_file():
        parser.error("Provide a trusted training_run or frozen_ensemble directory via --weights.")
    import torch
    from classifier import load_stack, infer, CLASSES
    device=args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(torch.get_num_threads(),6))
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with Image.open(args.image) as file:
        orig=file.convert("RGB")
        key=hashlib.sha256(struct.pack(">II",*orig.size)+orig.tobytes()).hexdigest()
        rgb=np.asarray(orig.resize((224,224),Image.Resampling.BILINEAR)).copy()
    models=load_stack(args.weights,device)
    def score(images):
        batch=torch.from_numpy(images).permute(0,3,1,2).contiguous().to(device).float()/255
        return infer(batch,*models)
    base=score(rgb[None])[0]
    target=int(base.argmax())
    result={"predicted":CLASSES[target],"probabilities":dict(zip(CLASSES,base.tolist()))}
    print(CLASSES[target],format(base[target],".4%"),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.predict_only:
        labels=fixed_segments(rgb)
        if labels.max()+1 < 14:
            parser.error("Too few segments for the study's distinct validation masks.")
        try:
            design=make_masks(labels,key)
        except (AssertionError,ValueError,IndexError,StopIteration) as exc:
            raise ValueError("Image segmentation cannot support the fixed mask design. Try --predict-only.") from exc
        z=design["z"]
        n,w=design["new"][0],design["complement"][0]
        selected=np.arange(len(z)) if args.compare else np.r_[n,w[1:]]
        p=np.empty(len(z));p.fill(np.nan);p[0]=base[target]
        fill=np.rint(rgb.mean(axis=(0,1))).astype(np.uint8)
        for start in range(1,len(selected),args.batch):
            idx=selected[start:start+args.batch]
            images=np.where(z[idx][:,labels,None],rgb,fill)
            p[idx]=score(images)[:,target]
        fits,_=train(key,42,labels,z[n],p[n],z[w],p[w])
        result.update(seed=42,regions=int(labels.max()+1),fitting_inputs=256,scored_images=len(selected))
        result["near_effects_pp"]={}
        for name,(small,wide) in fits.items():
            effect=100*importance(small,1.-z[n[1:]],1)
            order=np.argsort(-abs(effect),kind="stable")
            result["near_effects_pp"][name]={str(j):float(effect[j]) for j in order}
            print(name,[(int(j),round(float(effect[j]),3)) for j in order[:5]])
            overlay=rgb.copy()
            for j in order[:5]:
                if abs(effect[j])<1e-10: continue
                color=np.array([0,144,245] if effect[j]>0 else [218,25,112])
                overlay[labels==j]=np.rint(.48*rgb[labels==j]+.52*color)
            Image.fromarray(overlay).save(args.out/(name+".png"))
        result["broad_effects_pp"]=(100*importance(fits["L0"][1],1.-z[w[1:]],1)).tolist()
        np.save(args.out/"regions.npy",labels)
        if args.compare:
            from replay import evaluate
            panel=dict(labels=labels,z=z,p=p,small=design["new"],broad=design["complement"],
                       standard=design["standard"],test_near=design["test_near"],
                       test_ordinary=design["test_broad"],pair_near=design["pair_near"],
                       pair_ordinary=design["pair_broad"])
            np.savez_compressed(args.out/(key+".npz"),**panel)
            result["comparison"]={name:{k:(v if np.isfinite(v) else None) for k,v in row.items()}
                                  for name,row in evaluate(key,panel).items()}
    (args.out/"scores.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
