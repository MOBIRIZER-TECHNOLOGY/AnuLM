# Multimodal stress test on the phone (OPPO CPH2681, 3.7 GB RAM)

Made by `make_stress.py`, scored by `score_stress.py`.

## Speech (phone)

120/120 clips ran; errors: 0

| Condition | English WER | Hindi WER | Median time per clip |
|---|---|---|---|
| clean | 15.8% | 51.1% | 2.3 s |
| babble 10 dB | 37.6% | 62.6% | 2.3 s |
| babble 0 dB | 100.8% | 130.5% | 2.4 s |
| quiet -25 dB | 18.0% | 45.4% | 2.3 s |
| 8 kHz line | 15.8% | 51.7% | 2.3 s |
| long 28 s | 15.4% | 55.4% | 8.5 s |
| over 30 s | 11.8% | 55.7% | 16.5 s |

- silence: wrote ''
- noise: wrote ''
- long-en-45s (45.06 s, longer than 30 s): 129 words written; reference has 127
- long-hi-45s (46.2 s, longer than 30 s): 105 words written; reference has 115

### Spoken commands with background talk (10 dB)

Same tool 10/14; same tool and arguments 8/14.

- v01: clean `set an alarm for six thirty to morrow morning` → noisy `set an alarm for sixty morning trouble bring a more nice night` same tool
- v02: clean `set a timer for ten minutes` → noisy `set a timer for ten minutes` same
- v03: clean `reminding me at eight pm to lock the shop` → noisy `reminding me of at eight pm to lock the shop` same tool
- v04: clean `call the amulet` → noisy `कॉल the amulets` DIFFERENT
- v05: clean `turn on the flashlight` → noisy `turn on the flashlight` same
- v06: clean `what time is it` → noisy `what time is it 20` same
- v07: clean `what is fifteen percent of 2000` → noisy `what is fifteen percent of 2000` same
- v08: clean `add milk and eggs to my shopping list` → noisy `add milk and eggs to my shoping list` DIFFERENT
- v09: clean `show my notes` → noisy `show my names` DIFFERENT
- v10: clean `what is the weather today` → noisy `one is the weather today` same
- v11: clean `someone on a call is asking for my ott` → noisy `कुछ on a call is asking for my ott` same
- v12: clean `how does it work` → noisy `how does pi work` same
- v13: clean `send a message to nine eight seven six five four one 0 saying i will be late` → noisy `send a message to nine six five four one one one two o'clock saying i will be late` same
- v14: clean `call 97 sixteen six five four one 0` → noisy `कॉल 97 sixt two to one 0` DIFFERENT

## Images (phone)

95/160 images ran; errors: 0

| Version | Same answer as the original | Median time |
|---|---|---|
| orig | - | 2.6 s |
| dark | 4/14 | 2.5 s |
| rot90 | 1/14 | 2.6 s |
| tiny | 0/14 | 2.4 s |
| grey | 2/13 | 2.6 s |
| blur | 1/13 | 2.7 s |
| jpeg q10 | 2/13 | 2.4 s |

Examples (caption of the original, then the dark and rotated versions):
- look-caption-01-orig: 'A medium view of a gray concrete floor with a large metal door that is placed on the left side of the floor. The door has a small wooden frame that is made up of a thin plastic she'
- look-caption-01-dark: 'A sink with a water bottle on it. There is a wooden floor and a wall.'
- look-caption-01-rot90: 'A bathroom, on the left side of the image there is a sink. On the right side of the image there are some objects and a water bottle in the background.'
- look-caption-05-orig: 'An outdoor view of a large number of cars parked on the road. The cars, which are parked in the front, are of different colors.'
- look-caption-05-dark: 'A few vehicles on the road. There are some trees in the background and there is a fence at the bottom of the image.'
- look-caption-05-rot90: 'An outdoor view of a white, black and white car parked in the front of a large white vehicle. The car is parked on the left side of the road.'
