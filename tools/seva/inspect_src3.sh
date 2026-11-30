S=/opt/wm/src/stable-virtual-camera
cd $S || exit 0
echo '== utils.py'; cat seva/utils.py | head -80
echo '== autoencoder.py'; cat seva/modules/autoencoder.py | head -40
echo '== conditioner.py'; cat seva/modules/conditioner.py
echo '== eval.py imports'; grep -nE '^from|^import' seva/eval.py
echo '== dust3r refs'; grep -rnE 'dust3r|Dust3r' seva demo.py --include=*.py | cut -c1-160 | head
echo '== demo.py dtype/device/main'; grep -nE 'dtype|bfloat16|float16|autocast|\.to\(|device|def main|load_model\(|AutoEncoder\(|CLIPConditioner\(|camera_scale|num_targets|L_short|traj_prior|chunk' demo.py | cut -c1-170 | head -60
true
