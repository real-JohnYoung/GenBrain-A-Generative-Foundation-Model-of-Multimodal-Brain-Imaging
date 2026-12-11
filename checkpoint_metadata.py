from argparse import Namespace


def public_training_args(args):
    """Keep model settings in checkpoints and leave local file locations out."""
    fields = (
        "model", "image_size", "epochs", "global_batch_size", "global_seed",
        "num_workers", "log_every", "ckpt_every", "ckpt_epoch", "modality_num",
        "disease_num", "image_part_num", "finetune_mode", "finetune_block", "lr",
    )
    return Namespace(**{key: getattr(args, key) for key in fields if hasattr(args, key)})
