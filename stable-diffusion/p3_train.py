import pytorch_lightning as pl
from torch.utils.data import DataLoader
from p3_dataset import MyDataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint

# Configs
resume_path = "/content/drive/MyDrive/controlnet_last.ckpt"
batch_size = 8
logger_freq = 400
learning_rate = 1e-5
sd_locked = True
only_mid_control = False
max_epochs = 6

# First use cpu to load models. Pytorch Lightning will automatically move it to GPUs.
model = create_model(r"/content/drive/MyDrive/cldm_v15.yaml").cpu()
model.load_state_dict(load_state_dict(resume_path, location='cpu'))
model.learning_rate = learning_rate
model.sd_locked = sd_locked
model.only_mid_control = only_mid_control


# Misc
dataset = MyDataset()
dataloader = DataLoader(dataset, num_workers=4, batch_size=batch_size, shuffle=True)
logger = ImageLogger(batch_frequency=logger_freq)
checkpoint_callback = ModelCheckpoint(
    every_n_epochs=1,
    save_last=True,
    dirpath="/content",
    filename="controlnet_last"
)
trainer = pl.Trainer(
    gpus=1,
    precision=32,
    callbacks=[logger, checkpoint_callback],
    max_epochs=max_epochs
)


# Train!
trainer.fit(model, dataloader)
