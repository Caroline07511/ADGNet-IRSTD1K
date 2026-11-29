# ADGNet-IRSTD1K (`splgmamba-v2` 鍒嗘敮 鈥?Exp 2.3v2: Scale-Aligned SPLGMamba-v2锛屾棤 Fv1)

鏈垎鏀熀浜?`splgmamba`锛圛RSTD-1K 720/80/201 Phase 1 鍗忚锛夛紝閽堝 v1 瀹為獙鏆撮湶鐨勫垎杈ㄧ巼閿欓厤銆佺獥鍙ｈ竟鐣屾埅鏂€佸綊涓€鍖?鍒濆鍖栨壈鍔ㄥ強杩囨嫙鍚堥棶棰樿繘琛屼簡绯荤粺閲嶆瀯锛?
## 鏍稿績鏋舵瀯鏀硅繘锛圫PLGMamba-v2锛?
1. **灏哄害涓ユ牸瀵归綈锛圫cale-Aligned 4-Stage Mamba锛?*锛?   - `x0_0` (`256脳256`, `C=16`)锛?*鐩磋繛 `conv0_0 鈫?DualStreamFusion 0`**锛堜笉鍔?SDR/Mamba锛屼繚鎶?1~3px 绾㈠灏忕洰鏍囷級锛?   - `x1_0` (`128脳128`, `C=32`)锛歚SDR' 鈫?Local Mamba' (w=16, 64 wins 脳 256 tokens)`锛?   - `x2_0` (`64脳64`, `C=64`)锛歚SDR' 鈫?Local Mamba' (w=8, 4096 tokens 鈫?64 wins 脳 64 tokens)`锛?   - `x3_0` (`32脳32`, `C=128`)锛歚SDR' 鈫?Global Mamba' (L=1024)`锛?   - `x4_0` (`16脳16`, `C=256`)锛歚conv4_0 鈫?Global Mamba' (L=256)`锛堟棤 SDR'锛夈€?2. **妯″潡鍐呴儴淇**锛?   - **`SDR'`**锛歚BatchNorm2d` 鏇夸唬 `GroupNorm(1, C)`锛沗Avg+Max` 鍙屾睜鍖栭€氶亾娉ㄦ剰鍔涳紙`hidden=max(C//4, 8)`锛夛紱澶栧洿闆跺垵濮嬪寲娈嬪樊锛坄alpha=0` 绮剧‘鎭掔瓑鍒濆鍖栵級銆?   - **`Local/Global Mamba'`**锛歚in_proj` 鎷嗗嚭淇″彿 `s` 涓庨棬鎺?`z` 鍚庯紝**浠呭 `s` 鍦ㄥ垏绐楀墠鍋氭暣鍥?`3脳3 DWConv + SiLU`**锛屼繚鐣欒法绐楄竟鐣岃繛閫氭€э紱`dt_rank=max(ceil(C/16), 4)`锛涚Щ闄ゅ啑浣?`2脳 FFN` 骞跺姞鍏?`DropPath(0.1)`銆?   - **`GCSF'`**锛氳В鐮佸櫒鍏ュ彛鍗曟 `Bilinear 鈫慲锛涘唴閮?`1脳1 Proj(T)` 涓?`L` 鎷兼帴璁＄畻闂ㄦ帶鍜屽€欓€夌壒寰侊紝`gamma=0` 绮剧‘鎭掔瓑鍒濆鍖栵紱澶栭儴瑙ｇ爜鍣ㄤ粛鎷兼帴鏈姇褰辩殑 `T`銆?3. **浼樺寲涓庤缁冪ǔ瀹氭€?*锛?   - `AdamW` 瀵?`A_log`銆乣D`銆乣dt_proj_bias`銆佹墍鏈夋畫宸?scale銆乣Norm` 鍜?`bias` 璁剧疆 `weight_decay=0.0`锛?   - 鍔犲叆 `grad_clip=1.0` 鍜?10-epoch 绾挎€?Warmup锛坄CosineAnnealingLRw10`锛夈€?
## 鍑嗗鍥哄畾鍒掑垎

```bash
python experiments/prepare_irstd1k.py --source /home/yyt/MM26-ADGNet/datasets/IRSTD-1K --out /path/to/prepared-irstd1k
```

## 璁粌涓庢祴璇?
```bash
python experiments/run_irstd1k.py train --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-splgmamba-v2-train --gpu 0 --seed 42
python experiments/run_irstd1k.py test --prepared /path/to/prepared-irstd1k --clip /home/yyt/MM26-ADGNet/clip-vit-base-patch16 --run-dir /path/to/irstd1k-splgmamba-v2-test --gpu 0 --ckpt /path/to/best_mIoU_on_IRSTD-1K.pth.tar
```
