# Stable Diffusion V1.5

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

## Usage

### Dragon

```bash
./genimage.py "A dragon flying over a castle spitting fire."
```
![dragon](examples/dragon.png)

### Tropical Island

```bash
./genimage.py "A photo of a tropical island at sunset."
```
![island](examples/island.png)

### Cat

```bash
./genimage.py "An orange cat playing with a ball of whool."
```
![cat](examples/cat.png)


## Reverences

- https://machinelearningmastery.com/running-stable-diffusion-with-python/#
- https://github.com/huggingface/diffusers
