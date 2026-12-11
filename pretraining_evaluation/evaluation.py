
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import os
import sys,os
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import create_diffusion
import argparse
import pandas as pd
from models import DiT_models
import json
import numpy as np
from tqdm import tqdm


def find_model(model_name):
    assert os.path.isfile(model_name), f'Could not find DiT checkpoint at {model_name}'
    checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage)
    if "model" in checkpoint:  # supports checkpoints from train.py
        checkpoint = checkpoint["model"]
    return checkpoint


def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(args.data_info, 'r') as file:
        data_info = json.load(file)
        image_data_info = data_info['Image Data']
        condition_info = data_info['Condition Data']

    model = DiT_models[args.model](condition_info=condition_info).to(device)

    ckpt_path = args.ckpt
    state_dict = find_model(ckpt_path)
    model.load_state_dict(state_dict)

    model.eval()  # important!
    model.class_dropout_prob = -1
    diffusion = create_diffusion(str(args.num_sampling_steps))

    sample_data = pd.read_csv(args.sample_file)
    n = len(sample_data)
    subject_id_labels = sample_data['subject_id'].astype(int).tolist()
    age_labels = sample_data['age'].astype(float).tolist()
    sex_labels = sample_data['sex'].astype(int).tolist()

    batch_size = args.batch_size
    save_dir = os.path.join(args.save_dir,f"epoch_{args.ckpt_epoch}")

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    print("Begin sampling...")
    for i in range(0, n, batch_size):  # (0, n, batch_size)

        subject_id_batch = subject_id_labels[i:i + batch_size]
        age_batch = age_labels[i:i + batch_size]
        sex_batch = sex_labels[i:i + batch_size]

        real_sub_num = len(subject_id_batch)
        modality_batch = [m for m in range(args.modality_num)] * real_sub_num

        z = torch.randn(real_sub_num * args.modality_num, 1, args.image_size, device=device)
        y1 = torch.tensor(age_batch, dtype=torch.float32, device=device).repeat_interleave(args.modality_num)
        y2 = torch.tensor(sex_batch, dtype=torch.int32, device=device).repeat_interleave(args.modality_num)
        y3 = torch.tensor(modality_batch, dtype=torch.int32, device=device)

        z = torch.cat([z, z], 0)  # Uncomment if intentionally doubling z

        real_batch_size = real_sub_num * args.modality_num

        y1_null = torch.tensor([0] * real_batch_size, dtype=torch.int32, device=device)
        y1 = torch.cat([y1, y1_null], 0)

        y2_null = torch.tensor([2] * real_batch_size, dtype=torch.int32, device=device)
        y2 = torch.cat([y2, y2_null], 0)

        y3_null = torch.tensor([args.modality_num] * real_batch_size, dtype=torch.int32, device=device)
        y3 = torch.cat([y3, y3_null], 0)
        # Assert tensor shapes

        assert y1.shape == y2.shape == y3.shape, "Condition tensors must have the same shape"

        model_kwargs = dict(y1=y1, y2=y2, y3=y3, cfg_scale=args.cfg_scale)

        with torch.no_grad():
            # Perform sampling with the diffusion model
            if args.use_ddim:
                samples = diffusion.ddim_sample_loop(
                    model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device
                )
            else:
                samples = diffusion.p_sample_loop(
                    model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device
                )

        samples, _ = samples.chunk(2, dim=0)

        save_batch_data(subject_id_batch, samples.cpu(), save_dir, image_data_info, args.modality_num)

        print(f"Batch {i // batch_size + 1} saved successfully.")
    
    print(f"All generated images and metadata saved in {save_dir}")


def save_batch_data(subject_id_batch, data, save_dir, image_data_info, modality_num):
    for i, subject_id in enumerate(subject_id_batch):
        addr = os.path.join(save_dir, f"generated_{subject_id}")
        os.makedirs(addr, exist_ok=True)
        # Correct slicing with colon
        subject_id_data = data[i * modality_num:(i + 1) * modality_num]
        for index, x in enumerate(subject_id_data):
            modality = image_data_info[str(index)]['modality']
            mean = image_data_info[str(index)]['mean']
            std = image_data_info[str(index)]['std']
            x = (x * std + mean).numpy()
            # Provide the array to save
            np.save(os.path.join(addr, f"{modality}.npy"), x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-Brain-L/256")
    parser.add_argument("--cfg-scale", type=float, default=1.2)
    parser.add_argument("--num-sampling-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=228453)
    parser.add_argument("--ckpt", type=str, default='Path_to_GenBrain_ckpt/0000200.pt')
    parser.add_argument("--ckpt_epoch", type=int, default=200)
    parser.add_argument("--save_dir", type=str, default='Path_to_Evaluation/avg_evaluations_model')
    parser.add_argument("--data_info", type=str, default="../labels/data_info.json")
    parser.add_argument("--sample_file", type=str, default="Path_to_Evaluation_Files")
    parser.add_argument("--batch_size", type=int, default=5, help="Number of samples per batch")
    parser.add_argument("--modality_num", type=int, default=34, help="Number of modalities per sample")
    parser.add_argument("--use_ddim", default=True)
    args = parser.parse_args()
    main(args)