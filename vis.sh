#Kvasir
echo python3 -W ignore test.py --model MANet --dataset Kvasir --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&
python3 -W ignore test.py --model MANet --dataset Kvasir --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&

#CVC_Clinic
echo python3 -W ignore test.py --model MANet --dataset CVC_Clinic --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&
python3 -W ignore test.py --model MANet --dataset CVC_Clinic --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&

#ETIS
echo python3 -W ignore test.py --model MANet --dataset ETIS --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&
python3 -W ignore test.py --model MANet --dataset ETIS --ckpt_dir path-to-your-ckpt -ckpt iou_best.pth --visual &&


echo Visualization done