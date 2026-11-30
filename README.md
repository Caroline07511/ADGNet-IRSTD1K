# ADGNet-IRSTD1K (`gate-fv1234` 鍒嗘敮 鈥?闂ㄦ帶灏哄害娑堣瀺: Baseline + Fv1+Fv2+Fv3+Fv4)

鏈垎鏀熀浜?`gate`锛圛RSTD-1K 720/80/201 Phase-1 纭畾鎬у崗璁級锛屽皢鑳屾櫙鐭绌洪棿闂ㄦ帶锛坄BackgroundSpatialGate`锛夋寕杞藉埌 **Fv1+Fv2+Fv3+Fv4** 瀵瑰簲鐨勮烦杩炶緭鍑猴紙x0_0_skip ~ x3_0_skip (256/128/64/32, C=16/32/64/128)锛夛紝鏂板鍙傛暟閲?**+73,476**銆?
- 鍚敤闂ㄦ帶灞傜骇锛歚--gate-levels 1,2,3,4`
- 鎻掑叆浣嶇疆锛氬搴?`dualFusion`锛圓DBI + AFA锛夎緭鍑轰箣鍚庛€丏ecoder 鎷兼帴涔嬪墠锛堜笉鎵板姩 Encoder 楠ㄥ共涓?`DualStreamFusion` 鍐呴儴锛夈€?
## 鍑嗗鍥哄畾鍒掑垎涓庢潅娉㈢煭璇紙涓?`gate` 鍒嗘敮鍏辩敤鍚屼竴浠?prepared 鐩綍鍗冲彲锛?
```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k-gate
```

## 璁粌涓庢祴璇?
```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k-gate --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-350ep-gate-fv1234-s42 --gpu 0 --seed 42
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k-gate --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-gate-fv1234-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
