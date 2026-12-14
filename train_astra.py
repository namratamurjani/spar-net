import argparse, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from astra_model import ResidualUNet

class Pairs(Dataset):
    def __init__(self, root, split):
        d=Path(root)/split
        self.x=sorted((d/"noisy").glob("*.png")); self.y=sorted((d/"clean").glob("*.png"))
        if not self.x or len(self.x)!=len(self.y): raise RuntimeError(f"Missing/mismatched pairs: {d}")
    def __len__(self): return len(self.x)
    def __getitem__(self,i):
        x=np.asarray(Image.open(self.x[i]).convert("RGB"),dtype=np.float32)/255
        y=np.asarray(Image.open(self.y[i]).convert("RGB"),dtype=np.float32)/255
        x=torch.from_numpy(x).permute(2,0,1); y=torch.from_numpy(y).permute(2,0,1)
        if torch.rand(())<.5: x,y=x.flip(2),y.flip(2)
        if torch.rand(())<.5: x,y=x.flip(1),y.flip(1)
        return x,y

def psnr(a,b):
    mse=torch.mean((a-b)**2).item()
    return 99. if mse==0 else 10*np.log10(1/mse)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data"); p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=8); p.add_argument("--workers",type=int,default=0)
    p.add_argument("--out",default="checkpoints/astra_resunet.pt"); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device, torch.cuda.get_device_name(0) if device.type=="cuda" else "")
    tr,va=Pairs(a.data,"train"),Pairs(a.data,"val")
    tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=device.type=="cuda")
    vl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=device.type=="cuda")
    model=ResidualUNet(24).to(device); opt=torch.optim.AdamW(model.parameters(),lr=2e-4); loss_fn=nn.L1Loss()
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda"); best=float("inf")
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    for ep in range(1,a.epochs+1):
        start=time.time(); model.train(); total=0
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=="cuda"): pred=model(x); loss=loss_fn(pred,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); total+=loss.item()*x.size(0)
        model.eval(); vloss=vpsnr=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(device),y.to(device); pred=model(x)
                vloss+=loss_fn(pred,y).item()*x.size(0); vpsnr+=psnr(pred,y)*x.size(0)
        total/=len(tr); vloss/=len(va); vpsnr/=len(va)
        print(f"Epoch {ep}/{a.epochs} | train L1 {total:.5f} | val L1 {vloss:.5f} | PSNR {vpsnr:.2f} dB | {time.time()-start:.1f}s")
        if vloss<best:
            best=vloss; torch.save({"model_state_dict":model.state_dict(),"base":24,"epoch":ep,"val_l1":vloss,"val_psnr":vpsnr},a.out)
            print("Saved best:",a.out)
if __name__=="__main__": main()
