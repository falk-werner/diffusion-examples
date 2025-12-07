# Stable Diffusion V1.5 (Stepwise)

Use stable diffusion V1.5, print image of each generation.

## Setup

Create a new virtual python environment and enter it.

```bash
python3 -m venv venv
. venv/bin/activate
```

Install required dependencies.

```bash
pip3 install -r requirements.txt
```

## Example (Cat)

```bash
./genimage.py "An orange cat playing with whool."
```

![Cat 01](example/cat_01.png)
![Cat 02](example/cat_02.png)
![Cat 03](example/cat_03.png)
![Cat 04](example/cat_04.png)
![Cat 05](example/cat_05.png)
![Cat 06](example/cat_06.png)
![Cat 07](example/cat_07.png)
![Cat 08](example/cat_08.png)
![Cat 09](example/cat_09.png)
![Cat 10](example/cat_10.png)


## Reverences

- https://machinelearningmastery.com/running-stable-diffusion-with-python/#
- https://github.com/huggingface/diffusers
- https://huggingface.co/docs/diffusers/using-diffusers/write_own_pipeline
