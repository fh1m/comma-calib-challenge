![Five clouds of blue dots. In each, a green dot sits inside or beside a white ring](votes.png)

# Which way is forwards?

> The challenge, the videos and everything below the line are [comma.ai's](https://github.com/commaai/calib_challenge). This fork adds `still_point.py` and `answers/`.

Stick a phone to a windscreen and it'll be crooked by a degree or two. comma.ai's puzzle: from the video alone, say which way the car is *really* going, in every frame.

I forked this in 2023 and wrote nothing. In December 2026 I finished it.

**Error on the five marked videos: 7.32 %**, by comma's own script. Guessing "straight ahead" scores 100. The prize was for getting under 25 on the hidden five, and it was claimed long ago.

You can [watch it vote](https://fh1m.me/work/comma-calib/) in your browser.

## How

Look out of the front of a moving car. Everything flies outwards from one spot, and that spot is where you're going.

1. Follow a few hundred corners from one frame to the next. Follow them back again, and drop any that don't come home.
2. Let them vote on which way the camera moved. Drop the ones that disagree with nearly everybody. That's the lorry.
3. The phone's glued on, so take the middle of all the votes in the video.
4. Lean that a quarter of the way towards the last few seconds, in case the car's turning.

There's no training.

```bash
pip install numpy opencv-python
python3 still_point.py labeled/ answers/     # about ten minutes
python3 eval.py answers/
```

## Being honest

- **The first score was 174 %.** Every number was the right size and half of them were upside down. comma counts pitch upwards and I'd counted down. It's one minus sign in [their code](https://github.com/commaai/openpilot/blob/master/openpilot/common/transformations/camera.py). Nothing else changed.
- **One video's poor.** Video by video: 0.17, 0.12, 6.18, **38.84**, 1.26. The fourth is a drive round corners. When the car turns, the way it's going swings by up to ten degrees, and mine barely follows.
- **The lean isn't the best one.** Trusting the last few seconds completely would score 6.58. Turning that knob until the mark goes up would be learning these five videos, so it's been left alone.
- **It hasn't been sent in**, so there's no score on the hidden five.

---

Welcome to the comma.ai Calibration Challenge!
======

Your goal is to predict the direction of travel (in camera frame) from provided dashcam video.

- This repo provides 10 videos. Every video is 1min long and 20 fps.
- 5 videos are labeled with a 2D array describing the direction of travel at every frame of the video
  with a pitch and yaw angle in radians.
- 5 videos are unlabeled. It is your task to generate the labels for them.
- The example labels are generated using a Neural Network, and the labels were confirmed with a SLAM algorithm.
- You can estimate the focal length to be 910 pixels.


![picture](https://user-images.githubusercontent.com/6804392/116619874-e78a8180-a8f5-11eb-93e3-c9c852726db8.png)

Context
------
The devices that run [openpilot](https://github.com/commaai/openpilot/) are not mounted perfectly. The camera
is not exactly aligned to the vehicle. There is some pitch and yaw angle between the camera of the device and
the vehicle, which can vary between installations. Estimating these angles is essential for accurate control
of the vehicle. The best way to start estimating these values is to predict the direction of motion in camera
frame. More info  can be found in [this readme](https://github.com/commaai/openpilot/tree/master/common/transformations).

Deliverable
-----

Your deliverable is the 5 labels called 5.txt to 9.txt. These labels should be a 2D array that contains
the pitch and yaw angles of the direction of travel (in camera frame) of every frame of the respective videos.
Zip them up and e-mail it to givemeajob@comma.ai.


Evaluation
-----

We will evaluate your mean squared error against our ground truth labels. Errors for frames where the car
speed is less than 4m/s will be ignored. Those are also labeled as NaN in the example labels.

This repo includes an eval script that will give an error score (lower is better). You can use it to test your
solutions against the labeled examples. We will use this script to evaluate your solution. 


Hints
------
- Keep the goal and evaluation script in mind, creative solutions are allowed.
- Look at plots of your solutions before submitting.
- The dataset is tiny, use caution if using ML.


<s> $500 Prize </s> CLAIMED
------
The first submission that scores an error under 25% on the unlabeled set, will receive a $500 prize.
