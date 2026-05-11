#Kvasir
echo python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset Kvasir --num_classes 2 &&
python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset Kvasir --num_classes 2 &&

#CVC_Clinic
echo python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset CVC_Clinic --num_classes 2 &&
python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset CVC_Clinic --num_classes 2 &&

#ETIS
echo python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset ETIS --num_classes 2 &&
python3 -W ignore train.py --batch_size 36 --base_lr 3e-4 --max_epochs 200 --model MANet --dataset ETIS --num_classes 2 &&

echo Training done