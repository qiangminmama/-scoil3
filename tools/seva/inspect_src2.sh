S=/opt/wm/src/stable-virtual-camera
cd $S || exit 1
echo '== utils.load_model'; sed -n '25,60p' seva/utils.py
echo '== preprocessor dust3r'; sed -n '25,50p' seva/modules/preprocessor.py
echo '== autoencoder'; sed -n '1,30p' seva/modules/autoencoder.py
echo '== demo.py imports/preprocessor use'; grep -nE '^from|^import|Dust3r|DUST3R|preprocessor' demo.py | head -30
echo '== hf cache'; ls ~/.cache/huggingface/hub 2>&1
echo '== torch hub'; ls ~/.cache/torch/hub/checkpoints 2>&1
