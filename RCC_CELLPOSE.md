# Running full-field Cellpose on an allocated RCC GPU

Use the 3D LD Targeting pane for either backend. On the first session copy the worker and the selected weights to your RCC home. Example in microscope PowerShell (replace CNETID):

```powershell
scp "$HOME/LipidDrop-Imaging/napari-raman-widget/napari_raman_widget/rcc_cellpose.py" "$HOME/.cellpose/models/cpsam_v2" CNETID@midway3.rcc.uchicago.edu:
```

In your allocated GPU compute-node shell, activate a CUDA-enabled PyTorch environment with the same Cellpose version as the GUI (currently 4.2.1.1). Run:

```bash
python ~/rcc_cellpose.py --weights ~/cpsam_v2
```

Keep this shell open. The worker prints its compute-node hostname and a temporary session token. In a second PowerShell window open a tunnel, substituting the printed hostname for NODE and your username for CNETID:

```powershell
ssh -N -o ExitOnForwardFailure=yes -J CNETID@midway3.rcc.uchicago.edu -L 127.0.0.1:48731:127.0.0.1:48731 CNETID@NODE
```

In 3D LD Targeting choose RCC GPU, port 48731, and paste the token directly into the masked field. Select the same weights and run focused LD segmentation. The GPU worker stays warm until interrupted or the allocation expires. All planes are sent losslessly. The returned integer labels are scored locally. Compare the local and GPU mask overlays, object counts and best-focus planes on the same saved field before using GPU-derived targets. A disconnected tunnel or expired worker requires a new connection and a fresh run.

