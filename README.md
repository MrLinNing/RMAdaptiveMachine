# Parameter Efficient Machine Unlearning on Hybrid Resistive Memory based Compute-in-Memory Accelerators

Resistive memory compute-in-memory (RM-CIM) accelerators deliver energy-efficient inference, yet stochastic write-and-verify programming makes post-deployment updates costly. Here, we introduce a hybrid analogue–digital architecture that decouples static inference from dynamic adaptation by freezing pretrained weights in resistive memory (RM) arrays while storing trainable low-rank adaptation (LoRA) parameters in static random-access memory (SRAM). Across all workloads, digital LoRA branches first compensate for programming noise in the RM arrays and subsequently support approximate machine unlearning and continual learning without reprogramming the analogue backbone.

We demonstrate face recognition on a fabricated 180-nm RM-CIM chip. For speaker authentication and stylized image generation, we evaluate task performance and use architecture-level modeling to estimate inference energy. Relative to full-parameter RM updates, our approach reduces parameter-update operations by up to 99.64% and estimated deployment write energy by up to 99.996%, with up to 99.4% lower estimated inference energy than a GPU reference—reconciling nonvolatile in-memory computing with agile edge adaptation.

![framework](Figs/figure1.png)


## Task guides

- [Face recognition](FaceRecognition/README.md)
- [Speaker authentication](SpeakerAuthentication/README.md)
- [Stylized image generation](ImageGeneration/readme.md)

### LICENSE
MIT License

Copyright (c) Department of Electrical and Electronic Engineering, the University of Hong Kong
All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
