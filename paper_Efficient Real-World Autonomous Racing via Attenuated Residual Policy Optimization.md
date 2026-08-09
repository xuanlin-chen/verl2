

arXiv is now an independent nonprofit!
Learn more
×
License: arXiv.org perpetual non-exclusive license
arXiv:2603.12960v1 [cs.RO] 13 Mar 2026
Efficient Real-World Autonomous Racing via Attenuated Residual Policy Optimization
Raphael Trumpp, Denis Hoornaert, Mirco Theile, and Marco Caccamo
Abstract
Residual policy learning (RPL), in which a learned policy refines a static base policy using deep reinforcement learning (DRL), has shown strong performance across various robotic applications. Its effectiveness is particularly evident in autonomous racing, a domain that serves as a challenging benchmark for real-world DRL. However, deploying RPL-based controllers introduces system complexity and increases inference latency. We address this by introducing an extension of RPL named attenuated residual policy optimization (
α
-RPO). Unlike standard RPL, 
α
-RPO yields a standalone neural policy by progressively attenuating the base policy, which initially serves to bootstrap learning. Furthermore, this mechanism enables a form of privileged learning, where the base policy is permitted to use sensor modalities not required for final deployment. We design 
α
-RPO to integrate seamlessly with PPO, ensuring that the attenuated influence of the base controller is dynamically compensated during policy optimization. We evaluate 
α
-RPO by building a framework for 1:10-scaled autonomous racing around it. In both simulation and zero-shot real-world transfer to Roboracer cars, 
α
-RPO not only reduces system complexity but also improves driving performance compared to baselines—demonstrating its practicality for robotic deployment. Our code is available at: https://github.com/raphajaner/arpo_racing.

IIntroduction
Once primarily confined to arcade games [15], deep reinforcement learning (DRL) is now being successfully employed across a wide range of real-world domains [23]. However, deployment in real-world autonomous systems introduces new practical challenges, notably in the form of the widely discussed sim-to-real gap and the corresponding complicated task of thorough testing. Prior research has attempted to facilitate learning for such autonomous applications by introducing residual policy learning (RPL) [21, 13]. In this training paradigm, a DRL policy is trained to refine the output of a fixed base policy, typically a classical controller, which serves as a strong inductive bias during learning. RPL has been successfully applied to robotic applications such as manipulation [21, 13, 12], legged locomotion [14], drone control [31], and particularly autonomous racing  [7, 30, 25, 26].

Refer to caption
Figure 1:We test our proposed 
α
-RPO method by learning competitive real-world racing behavior with 1:10-scaled autonomous Roboracer cars. Compared to classical RPL, 
α
-RPO attenuates the contribution of the base policy during training, improving final performance while yielding a standalone neural policy at inference time for efficient deployment.
As an application, the 1:10-scaled autonomous racing series called Roboracer [17, 6], formerly known as F1TENTH, has emerged as a prime testbed for learning-based methods as it demands both real-time decision-making and robustness to uncertain conditions while providing well-defined objectives. Moreover, the ecosystem comes with a broad collection of controllers to compare or use as a base policy for RPL. As such, a large set of classical racing methods typically relies on offline racing line optimization and subsequent path tracking for deployment [3]. Although successful in Roboracer events [2], this approach is not fully autonomous; it depends on pre-computed global trajectories, rendering it unable to adapt to new environments online. Thus, reactive mapless methods, such as the follow-the-gap (FTG) controller [20], remain a popular choice for their reliability in real-world Roboracer competitions.

Recent work demonstrated the effectiveness of RPL for autonomous racing in the classical offline case [25, 11, 9] and in the reactive online scenario [30, 26]; they also include successful real-world deployments [9, 11]. A remaining primary challenge when using RPL is deciding on the static mixing parameter between the base and residual policies. Giving more weight to the residual policy might destabilize early training through poor random decisions. However, later in training, it may be necessary to allow the agent to override the base policy’s decisions. Popular methods [11, 25] simply restrict the scale of the residual policy’s total contribution to stabilize early training, meaning these works cannot fully explore the agent’s potential. In addition, these RPL-based agents must execute the base policy during deployment, thereby inheriting its specific input modality requirements. This dependence is particularly prohibitive when the base policy relies on localization, as it increases computation and complicates real-world deployment.

Currently, the prevailing approach in RPL relies on summing the base and residual actions with a static mixing factor. Only a few studies have explored adaptive aggregation techniques, e.g., [1, 12] present aggregation techniques for multiple base policies. Similarly, Nakhaei et al. [16] employ an adaptive mixing to bridge the gap between offline and online settings. However, their method primarily modulates the base policy to mitigate dynamics shifts without removing it. The full attenuation during online RPL training has not yet been a targeted objective, despite the compelling motivation for it.

Accordingly, we introduce attenuated residual policy optimization (
α
-RPO), in which the weight of the base policy is gradually attenuated to zero throughout training. Thus, 
α
-RPO takes advantage of the early strong inductive bias of the base policy to bootstrap learning while allowing the residual policy to make categorically different decisions at the end of training. However, an implication of continuously altering the weighing between the base and residual policies is that the environment is non-stationary from the perspective of the residual policy during training. We mitigate this aspect by integrating 
α
-RPO directly into proximal policy optimization (PPO) [19], employing PPO’s importance sampling-based objective to compensate for the non-stationarity induced by the weight attenuation schedule.

Since 
α
-RPO yields a standalone neural policy at the end of training, real-world deployment is significantly simplified alongside possible fast GPU-based inference. This inference efficiency mirrors that of lightweight behavior cloning (BC) architectures like TinyLidarNet [29], but 
α
-RPO optimizes the policy via active interaction to ensure robustness to unseen states and the ability to outperform the base policy. Moreover, 
α
-RPO naturally avoids the common catastrophic forgetting inherent to teacher-student approaches such as [28], thereby improving stability. Additionally, 
α
-RPO stands in contrast to methods such as FastRLAP [22], which are designed specifically for real-world fine-tuning of a base policy; our method instead is designed for zero-shot real-world transfer of a standalone neural policy after training in simulation.

Given the Roboracer platform’s suitability as a real-world testbed and the widespread use of RPL in autonomous racing, we benchmark 
α
-RPO by developing a methodology for learning competitive racing behavior with Roboracer cars. As shown in Figure 1, we emphasize the autonomy aspect by focusing on the reactive online planning case at deployment and stressing generalization for zero-shot real-world transfer.

Our key contributions are: (1) the introduction of 
α
-RPO, a novel extension of RPL; (2) which we built upon to propose an autonomous racing framework for Roboracer racing; and (3) our empirical demonstration that 
α
-RPO provides an effective inductive bias for learning competitive racing behavior with efficient real-world deployment. We see potential for widespread adoption of 
α
-RPO in other fields of robotics and facilitate further development by releasing our source code1.

IIBackground
II-ADeep Reinforcement Learning
Let the stochastic action policy 
π
θ
​
(
a
|
s
)
, parametrized by 
θ
, be used in a Markov decision process (MDP) for model-free DRL with tuple 
(
𝒮
,
𝒜
,
P
,
R
,
γ
)
. The policy is the mapping of observed states 
s
∈
𝒮
 to a probabilistic space 
𝒫
​
(
𝒜
)
 over the continuous actions 
a
∈
𝒜
. A scalar reward 
r
t
=
R
​
(
s
t
,
a
t
,
s
t
+
1
)
 is obtained when the system transitions to a new state 
s
t
+
1
 from 
s
t
 with 
t
 denoting the timestep. The probability of transitioning to 
s
t
+
1
 is defined by 
P
:
𝒮
×
𝒜
→
𝒫
​
(
𝒮
)
 and 
γ
∈
(
0
,
1
]
 is a discount factor. The expected return 
V
π
θ
​
(
s
)
=
𝔼
π
θ
​
[
∑
l
=
0
∞
γ
l
​
r
t
+
l
∣
s
t
=
s
]
 is maximized by the optimal policy 
π
θ
∗
=
arg
⁡
max
π
θ
⁡
V
π
θ
​
(
s
)
,
∀
s
∈
𝒮
.

In PPO [19], the stochastic action policy 
π
θ
​
(
a
|
s
)
 is parametrized by the policy network 
f
θ
​
(
s
)
 with weights 
θ
. This on-policy DRL method updates the weights 
θ
k
 at iteration 
k
 with respect to the advantage function 
A
π
θ
k
​
(
s
,
a
)
=
Q
π
θ
k
​
(
s
,
a
)
−
V
ϕ
π
θ
k
​
(
s
)
. The state value 
V
ϕ
π
θ
k
​
(
s
)
 is estimated by the critic network 
f
ϕ
​
(
s
)
 with weights 
ϕ
. The (clipped) PPO objective is given by

ℒ
P
​
(
θ
)
=
𝔼
𝒟
k
​
[
min
⁡
(
ρ
t
​
(
θ
)
​
A
t
,
clip
⁡
(
ρ
t
​
(
θ
)
,
1
−
ϵ
,
1
+
ϵ
)
​
A
t
)
]
,
(1)
where 
A
t
≡
A
π
~
θ
k
​
(
s
t
,
a
t
)
. The expectation in  (1) is taken over the empirical distribution 
(
s
t
,
a
t
)
∼
𝒟
k
 induced by the behavior policy 
π
~
θ
k
 on the dataset 
𝒟
k
=
{
τ
j
}
 of trajectories 
τ
j
=
{
(
s
t
,
a
t
,
r
t
,
s
t
+
1
)
}
t
=
0
T
−
1
 with 
T
 timesteps. Clipping the probability ratio 
ρ
t
​
(
θ
)
=
π
θ
​
(
a
t
|
s
t
)
π
~
θ
k
​
(
a
t
|
s
t
)
 with hyperparameter 
ϵ
 increases training stability by limiting the divergence of the updated policy 
π
θ
k
+
1
 from the behavior policy 
π
~
θ
k
. The ratio 
ρ
t
 can be interpreted as an importance sampling term, easing the on-policy requirement to update (1).

II-BResidual Policy Learning
RPL [21, 13] is a DRL paradigm that constructs the action policy 
π
θ
(
⋅
|
s
)
 by fusing a static base policy 
μ
B
​
(
s
)
, typically a classical controller, with a learned residual function 
f
R
,
θ
​
(
s
)
 parameterized by a deep neural network (DNN). The residual network’s weights 
θ
 are optimized using classical DRL.

Formally, let the fused action policy 
π
θ
(
⋅
|
s
)
 be a probability distribution 
D
​
(
h
θ
​
(
s
)
;
Λ
)
. The distribution parameters 
h
θ
​
(
s
)
∈
ℋ
 are determined by a fusion map 
ℱ
, which combines the base and the residual components according to

h
θ
​
(
s
)
=
ℱ
​
(
μ
B
​
(
s
)
,
f
R
,
θ
​
(
s
)
;
ω
)
,
(2)
π
θ
(
⋅
|
s
)
:=
D
​
(
h
θ
​
(
s
)
;
Λ
)
,
where 
Λ
 denotes distribution constraints, e.g., action bounds, and 
ω
∈
[
0
,
1
]
 is a constant mixing factor.

Several works [25, 9] instantiate 
ℱ
 as additive fusion in action space, 
a
=
μ
B
​
(
s
)
+
ω
⋅
a
R
, where 
a
R
 is sampled from a residual distribution parameterized by 
f
R
,
θ
​
(
s
)
 or treated deterministically as the direct output. Recently, [26] showed the advantages of modeling 
D
 as a Truncated-Gaussian distribution 
𝒩
[
a
,
b
]
​
(
μ
,
σ
2
)
 [4]. This distribution is a renormalized probability density that enforces bounds 
[
a
,
b
]
 via truncation instead of hard clipping or squashing. Unlike non-linear squashing, e.g., Tanh-Gaussian, the Truncated-Gaussian guarantees local consistency with the base action: at zero residual mean, the mode of the fused policy 
π
θ
(
⋅
|
s
)
 coincides with the base action 
μ
B
​
(
s
)
. This ensures that the base policies’ inductive bias is correctly preserved during early training.

II-CVehicle Model Dynamics with Pacejka Tires
The state vector of a race car can be modeled as a dynamic single‐track with nonlinear tire forces [9] given by

𝐱
=
[
x
y
δ
v
ψ
ψ
˙
β
]
𝖳
,
(3)
with the global vehicle position in 
x
,
y
 coordinates and vehicle orientation 
ψ
. Moreover, the state contains the vehicle’s steering angle 
δ
 and driving speed 
v
 in addition to the slip angle 
β
 and yaw rate 
ψ
˙
. The model input consists of the steering velocity 
δ
˙
 and longitudinal acceleration 
a
. For the nonlinear tire model, the front and rear tire slip angles are

α
f
=
arctan
⁡
−
v
y
−
ℓ
f
​
ψ
˙
v
x
+
δ
,
α
r
=
arctan
⁡
−
v
y
+
ℓ
r
​
ψ
˙
v
x
,
(4)
where 
ℓ
f
,
ℓ
r
 are the distances from the center of gravity to the front and rear axles. Given the normal loads 
F
z
,
i
 of the front and rear tires 
i
∈
{
f
,
r
}
, the corresponding lateral tire forces 
F
y
,
i
 are calculated using Pacejka’s Magic Formula [18]

F
y
,
i
=
μ
D
i
F
z
,
i
sin
(
C
i
arctan
(
B
i
α
i
−
E
i
[
B
i
α
i
−
arctan
(
B
i
α
i
)
]
)
)
,
(5)
where 
μ
 is the friction coefficient and 
(
B
i
,
C
i
,
D
i
,
E
i
)
 are tire-specific parameters. This model captures realistic driving effects such as understeering and slip in simulation.

II-DAutonomous Racing Control
Autonomous racing control methods vary in their use of prior information. Reactive methods depend solely on onboard sensing, while map-based approaches require an offline optimized racing line and accurate localization at deployment.

The FTG controller [20] is a reactive LiDAR-based method that identifies the largest collision-free gap in the scan and steers toward its center. This logic allows racing without prior maps, but its limited foresight may lead to non-optimal trajectories. The Stanley controller [24] is a map-based path-tracking algorithm that computes steering from cross-track and heading errors relative to the reference line.

IIIAttenuated Residual Policy Optimization
We propose 
α
-RPO as a straight extension of RPL that is systematically integrated into PPO. The core idea of 
α
-RPO is the fusion mechanism: unlike standard RPL, we progressively attenuate the influence of the base policy 
μ
B
​
(
s
)
 over the course of training until it is fully removed—only the residual network 
f
R
,
θ
​
(
s
)
 is deployed at inference time as it fully determines the action policy 
π
θ
(
⋅
|
s
)
. As shown in Algorithm 1, 
α
-RPO follows the standard PPO algorithm but leverages the PPO objective to introduce the synchronization trick to mitigate consistency issues caused by the attenuation.

In the following, we assume 
D
 belongs to the family of Gaussian distributions, defined by the parameters 
(
μ
,
σ
)
∈
ℋ
.

III-APolicy Fusion
The policy fusion in 
α
-RPO extends (2) by introducing the iteration-dependent attenuation factor 
α
∈
[
0
,
1
]

h
θ
​
(
s
;
α
)
=
ℱ
​
(
μ
B
​
(
s
)
,
f
R
,
θ
​
(
s
)
;
α
)
(6)
π
θ
(
⋅
|
s
;
α
)
:=
D
​
(
h
θ
​
(
s
;
α
)
;
Λ
)
,
to control the base policy’s influence on the policy 
π
θ
(
⋅
|
s
;
α
)
 by defining the distribution’s parameters as

μ
:=
μ
θ
​
(
s
)
=
(
1
−
α
)
⋅
μ
B
​
(
s
)
+
max
⁡
(
α
,
α
init
)
⋅
f
R
,
θ
​
(
s
)
(7)
σ
:=
σ
θ
​
(
s
)
=
exp
(
f
R
,
θ
′
(
s
)
)
(
f
′
uses a separate head).
The constant coefficient 
α
init
∈
[
0
,
1
]
 sets the initial scaling of the residual network. We update 
α
 using a linear schedule

update
​
_
​
α
​
(
k
)
=
min
⁡
{
1
,
k
K
end
}
,
(8)
where 
K
end
 denotes the iteration after which the base policy is fully phased out. Given 
α
≈
0
 at the beginning of training and due to weight initialization, the agent primarily follows the base policy since 
𝔼
​
[
f
R
,
θ
​
(
s
)
]
≈
0
. As training progresses and 
α
 increases towards 
1
, the residual network 
f
R
,
θ
​
(
s
)
 gradually replaces 
μ
B
 until it becomes fully attenuated at 
α
=
1
.

Algorithm 1 
α
-RPO
1:for 
k
=
0
,
1
,
…
 do
2:  if not sync then
⊳
 (unsynchronized)
3:   Attenuation factor: 
α
k
+
1
←
update
​
_
​
α
​
(
k
)
4:   Set behavior policy 
π
~
θ
k
(
⋅
|
s
)
←
π
θ
k
(
⋅
|
s
;
α
k
+
1
)
5:  else
6:   Set behavior policy 
π
~
θ
k
(
⋅
|
s
)
←
π
θ
k
(
⋅
|
s
;
α
k
)
7:  end if
8:  Collect 
𝒟
k
 under 
π
~
θ
k
; compute 
R
^
t
 and 
A
π
~
θ
k
​
(
s
t
,
a
t
)
9:  if sync then
⊳
 (synchronized)
10:   Attenuation factor: 
α
k
+
1
←
update
​
_
​
α
​
(
k
)
11:  end if
12:  for epochs/minibatches do
13:   Import. sampl. ratio 
ρ
t
​
(
θ
;
α
k
+
1
)
←
π
θ
​
(
a
t
|
s
t
;
α
k
+
1
)
π
~
θ
k
​
(
a
t
|
s
t
)
14:   Update policy by maximizing 
ℒ
P
​
(
θ
;
α
k
+
1
)
15:   Update critic by minimizing 
ℒ
V
​
(
ϕ
)
16:  end for
17:  Update configuration: 
θ
k
+
1
←
θ
,
ϕ
k
+
1
←
ϕ
18:end for
III-BSynchronization Trick
As shown in Algorithm 1, naïvely updating 
α
 (lines 2–4) alters the behavior policy before data collection. Since the policy 
π
θ
(
⋅
|
s
;
α
)
 is explicitly conditioned on 
α
, and the residual network is agnostic to the external modification of the base policy’s influence, this creates a consistency issue. Specifically, if the behavior policy 
π
~
θ
k
←
π
θ
k
(
⋅
|
s
;
α
k
+
1
)
 uses the updated attenuation factor 
α
k
+
1
 when interacting with the environment, the sampled actions and probabilities diverge unintentionally from the original policy 
π
θ
k
(
⋅
|
s
;
α
k
)
, which resulted from the previous parameter update (line 17).

We mitigate this issue in 
α
-RPO by proposing the synchronization trick (lines 9–11): we use the behavior policy 
π
~
θ
k
←
π
θ
k
(
⋅
|
s
;
α
k
)
 to collect rollouts and calculate advantages while keeping 
α
k
 constant. Only after data collection is 
α
 updated to 
α
k
+
1
, immediately before the optimization loop. This ensures that the shifted influence of the base policy is implicitly absorbed into the importance sampling-based update of 
θ
k
 in PPO. This relies on the property that, due to the clipped importance sampling ratio 
ρ
t
, PPO tolerates mild off-policy updates, i.e., the loss can be computed using rollouts collected from 
π
~
θ
k
 using 
α
k
 while optimizing the target policy 
π
θ
 using 
α
k
+
1
. Consequently, this synchronization enables the unbiased use of the current policy for data collection while ensuring correct advantage calculation.

IVAutonomous Racing Framework
In this section, we develop an autonomous racing framework to demonstrate the efficacy of our proposed 
α
-RPO method. We build our framework upon the Roboracer platform, a popular real-world autonomous racing series [17, 6]. Our 
α
-RPO agent is trained in simulation for the autonomous control of a Roboracer car—with the goal of efficient, zero-shot transfer of the agent to the real-world platform after training.

IV-ARacing Environment
IV-A1Real-World Platform
As shown in Figure 1, the Roboracer platform utilizes 1:10-scale remote-control cars, equipped with a 2D LiDAR. This sensor enables the car to perceive its environment through distance measurements; in this case, to the racetrack walls. The resulting scan 
L
t
∈
ℛ
1081
 cover a field-of-view (FOV) of 270∘ and are obtained at 40 Hz. The cars are also equipped with an IMU sensor, allowing for direct measurement of the yaw rate 
ψ
˙
t
. The longitudinal speed 
v
t
long
 is estimated based on the motor position. The car’s control action 
a
=
[
δ
,
v
]
 consists of steering angle 
δ
 and target speed 
v
 as input to the car’s low-level controller.

IV-A2Simulation
We use a custom version of the Roboracer gym [17] with improved dynamics as simulator, based on the single-track model with the non-linear Pacejka tire model as discussed in Section II-C. The used tire coefficients are realistic estimates, but without real-world identification. We set the maximum vehicle speed to 
8.0
 
m
 
s
−
1
. The observation and control frequencies are fixed to 
40
 
Hz
, same as the real-world Roboracer’s. Sensor noise is simulated for the LiDAR scan, speed, and yaw rate measurements as Gaussian noise.

IV-B
α
-RPO Agent
We adopt [26] and set the policy distribution 
D
 in (6) as a Truncated-Gaussian 
𝒩
[
−
1
,
1
]
​
(
μ
,
σ
2
)
. The base and residual modules of the 
α
-RPO agent are:

• Base Module: Our default base module uses the Stanley controller as base policy 
μ
B
​
(
s
)
 and outputs the base action 
a
B
=
[
δ
B
,
v
B
]
. When using standard RPL, this controller would require localization during deployment. In contrast, 
α
-RPO leads to a fully reactive controller design, as the base policy is fully phased out by the end of training; position information is readily available during training. We also ablate using a FTG controller instead. See Section II-D for a description of the controllers.
• Residual Module: The residual network 
f
R
,
θ
​
(
s
)
 with weights 
θ
 parametrizes the state-dependent location 
μ
θ
​
(
s
)
 and scale 
σ
θ
​
(
s
)
 according to (7).
IV-B1State and Action Space
Using only measurements of on-board sensors available on the real-world platform, we define observations 
o
t
 at time 
t
 as

o
t
=
[
L
t
′
a
t
−
1
v
t
long
ψ
˙
t
]
⊤
,
(9)
with the preprocessed LiDAR scan 
L
t
′
 as the main modality. The raw scans 
L
t
∈
ℛ
1081
 are preprocessed by cropping the vector to the central 1,024 readings and normalized to [0, 1]. The normalized vector is downsampled using average pooling with a kernel size and stride of 2, resulting in the output vector 
L
t
′
∈
[
0
,
1
]
512
. To embed temporal information, we define the current state 
s
t
∈
𝒮
 as a stack of 
n
f
=
4
 consecutive observations 
s
t
:=
(
o
t
−
n
f
+
1
,
…
,
o
t
)
.

After obtaining the fused policy 
π
θ
(
⋅
|
s
)
, the target steering and speed are sampled 
a
t
∼
π
θ
(
⋅
|
s
)
, resulting in bounded values 
a
t
′
∈
[
−
1
,
1
]
 due to the used Truncated-Gaussian distribution. These values are rescaled to the vehicle’s physical action limits to form 
a
t
∈
𝒜
.

Refer to caption
(a)Return corresponding to the reward for lap progress 
d
t
+
1
cl
 of (10).
Refer to caption
(b)Cumulative number of crashes with the racetrack walls during training.
Refer to caption
(c)Total return; the zoomed figure shows the last 1M steps in detail.
Figure 2:Learning curves with the episodic values of the return during training, showing both the fraction of the return corresponding only to the lap progress (left) and the total sum (right). Additionally, the cumulative number of crashes during training is shown (mid). The agents are trained for 2.5M interaction steps on 15 different maps.
IV-B2Reward Formulation
We use the progress along the centerline 
d
t
cl
 as the main optimization target, i.e., the distance between projections of the car’s position onto the centerline at subsequent timesteps. In addition, our reward function

r
t
=
 0.1
⋅
d
t
+
1
cl
−
0.001
⋅
|
δ
t
+
1
−
δ
t
|
−
5
⋅
𝟏
c
,
(10)
penalizes large steering action changes between time steps and contains a penalty with 
𝟏
c
=
1
 for collisions with the walls.

IV-B3Attenuation Schedule
The attenuation factor 
α
 is scheduled using (8) with 
K
end
 set to 25 % of the total training steps. The initial scaling factor is set to 
α
init
=
1
, meaning that the base policy decreases gradually during training while the residual network scaling remains constant.

IV-B4Neural Network Architecture
We employ a DNN architecture comprising a shared encoder with separate heads for the residual network 
f
R
,
θ
 and critic network 
f
ϕ
, totaling 344,357 trainable parameters. The LiDAR encoder processes 
L
t
′
 by a stack of five 1D convolutional layers. To extract a compact feature representation from the convolutional feature maps, we apply a SpatialSoftmax layer [8] followed by Linear projection, yielding the final LiDAR embedding 
z
t
∈
ℝ
128
. The embedding 
z
t
 is concatenated with the encoded vehicle states 
h
t
 and normalized via LayerNorm in the Fusion Block. This fused feature vector serves as the input to the independent fully connected layers of the actor and critic heads. Appendix D contains a visualization of this DNN.

VExperiments
We use the presented autonomous racing framework to evaluate the performance of our proposed 
α
-RPO method. We first discuss simulation results, as this allows a detailed comparison to other methods. Eventually, we zero-shot transfer the agents trained with 
α
-RPO to the real world and conduct a study on a real-world racetrack using a Roboracer car.

V-1Training
We run training for 2.5 M timesteps, using 15 parallel environments to collect trajectories of 1024 timesteps. Due to the high efficiency of the methodology and parallelized training, full training takes less than 15 min on a workstation with an AMD Ryzen 9 9950X CPU and an NVIDIA GeForce RTX 5090 GPU. We ensure reproducibility by listing simulation parameters and hyperparameters of PPO in Appendix A.

V-2Racetracks
Our pipeline uses 15 synthetically generated racetracks during training. Additionally, another 6 racetracks are used for testing generalization: 5 are also synthetically generated, while the Munich racetrack is the SLAM-based map of our own real-world racetrack. Renderings of all racetracks are presented in Appendix B.

V-3Evaluation
We evaluate on against-the-clock races that finish after completion of 5 laps. Like in the Roboracer competitions, if a crash happens during evaluation, (1) the race is stopped and the car is relocated to the nearest point on the centerline, (2) a 5-second penalty is added to the lap time, and (3) the race resumes. Per-racetrack results are averaged over 10 different starting positions on the track. Unless otherwise stated, our presented results are mean values from 5 independent training runs with different seeds, and shaded areas show the corresponding standard deviation.

V-4Baselines
To provide comprehensive results, we include results from multiple related learning-based baseline methods: (1) standard RPL, (2) standard DRL, (3) DRL with BC-based pretraining of the actor using a recorded dataset of Stanley-based trajectories of 0.5 M steps, and (4) DRL with an additional self-supervised learning (SSL) for distilling the base action during training. All these methods use PPO with the same configuration as 
α
-RPO. Additionally, the two classical controllers, (5) FTG and (6) Stanley, are evaluated to provide a better perspective on the learning-based methods. Both controllers use a single set of parameters optimized for robustness to prevent collisions across all training racetracks, which may result in increased lap times on individual tracks.

V-ABenchmark
TABLE I:Simulated racing results, showing a subset of 7 training and 6 testing racetracks. The Munich racetrack is an SLAM-based map of our own real-world racetrack. A race finishes when 5 laps are completed. The acronym BCD is short for the BC+DRL method. Full results including all maps and DRL+SSL are shown in Appendix C.
Racetrack	Total race time 
[
↓
]
Collisions per lap 
[
↓
]
Maximum speed 
[
↑
]
FTG	Stanley	DRL	BCD	RPL	
α
-RPO	FTG	Stanley	DRL	BCD	RPL	
α
-RPO	FTG	Stanley	DRL	BCD	RPL	
α
-RPO
Train
 	
Abu Dhabi
67.54	50.41	48.50	46.29	48.16	44.02	0.00	0.00	0.03	0.00	0.09	0.00	4.32	5.06	4.81	4.72	5.15	5.15
London
 	71.04	55.72	55.73	50.05	52.57	47.58	0.00	0.00	0.20	0.00	0.04	0.00	5.03	4.81	5.00	4.84	5.10	5.29
Mexico City
 	55.78	41.15	37.51	37.54	37.78	35.53	0.04	0.00	0.00	0.00	0.00	0.00	4.78	5.21	5.10	4.92	5.37	5.50
New York
 	71.88	63.08	54.49	54.00	56.17	51.95	0.00	0.00	0.00	0.00	0.00	0.00	4.58	4.45	5.08	4.95	4.89	5.34
Paris
 	51.40	39.74	41.08	35.88	35.78	34.13	0.00	0.00	0.19	0.00	0.00	0.00	4.48	5.32	5.25	5.00	5.41	5.50
Sydney
 	55.95	44.52	40.18	40.16	40.43	38.37	0.00	0.00	0.00	0.00	0.00	0.00	4.94	4.98	5.23	4.91	5.38	5.44
…
Average Train
67.74	53.85	49.92	48.31	49.84	46.24	0.01	0.00	0.04	0.00	0.01	0.00	4.70	5.00	5.10	4.93	5.17	5.41
Test
 	
Buenos Aires
67.29	52.33	49.79	49.09	50.30	47.30	0.00	0.00	0.00	0.00	0.00	0.00	4.40	4.85	4.90	4.86	4.88	5.24
Istanbul
 	69.62	52.27	48.15	53.01	86.42	45.86	0.00	0.00	0.00	0.19	1.24	0.00	4.48	5.32	4.95	4.82	5.30	5.29
Madrid
 	66.91	53.51	49.66	49.09	50.87	47.28	0.00	0.00	0.00	0.00	0.00	0.00	4.97	4.46	5.03	4.88	4.79	5.32
Seoul
 	77.78	65.95	61.57	59.96	65.19	57.76	0.00	0.00	0.00	0.00	0.08	0.00	4.94	5.03	5.21	5.00	5.10	5.43
Toronto
 	76.31	65.20	59.63	57.92	62.67	55.58	0.00	0.00	0.00	0.00	0.00	0.00	5.18	4.60	5.16	4.95	4.95	5.35
Munich
 	38.10	32.77	41.87	33.60	32.71	28.91	0.00	0.00	0.41	0.14	0.01	0.00	3.41	4.29	4.69	4.70	4.46	4.92
Average Test
 	66.00	53.67	51.78	50.44	58.03	47.11	0.00	0.00	0.07	0.06	0.22	0.00	4.57	4.76	4.99	4.87	4.92	5.26
Refer to caption
(a)Ablation on the synchronization trick.
Refer to caption
(b)Ablation on the 
𝜶
 schedule.
Refer to caption
(c)Ablation on the DNN design.
Figure 3:Learning curves showing the progress-return for our ablation studies. We ablate the synchronization trick (left), longer 
α
-schedules (mid), and design aspects of the DNN (right).
V-A1Training Curves
We evaluate the training curves of 
α
-RPO in comparison to the baselines, visualizing first the reward corresponding to the progress 
d
t
+
1
cl
 of (10) as this is the best indicator of how fast the agents have learned to race. As expected, Figure 2(a) shows that using a base policy is a strong inductive bias that bootstraps early learning in 
α
-RPO and RPL as the vehicle can drive directly when learning starts. We see that 
α
-RPO and RPL initially perform very similarly for 0.6 M steps. After a short phase of instability, 
α
-RPO gains an edge in performance after approx. 0.8 M steps, eventually achieving the highest average progress of 0.99. This result supports the hypothesis that the base policy is only a meaningful inductive bias in early training but hinders optimal final performance, as RPL agents must continuously override the base policy’s behavior. As a result, after full training, DRL and RPL perform almost identically2.

Additionally, our results show that DRL-based methods can outperform RPL when using BC-based pretraining for the agent or adding a SSL loss during training. This reiterates our aforementioned hypothesis that using the base policy in RPL is primarily useful during early training but may lead to lower final performance. The additional result of 
α
-RPO w/ FTG demonstrates that, while 
α
-RPO benefits from the faster Stanley base policy, the learning paradigm provides a general improvement over all baselines. The results in Figure 2(b), which show the cumulative number of crashes during training, confirm this aspect since the DRL-based methods exhibit a substantially higher collision count during training. In contrast, both RPL and 
α
-RPO sustain less than 1,500 total collisions during training; BC-pretraining is also effective at reducing the large amount of collisions during the early learning phase. Notably, the 
α
-RPO agent using the FTG base policy causes fewer than 500 total crashes, likely since the Stanley already operates at a higher racing speed during exploration.

In general, it can be seen that 
α
-RPO leverages the advantages of RPL during early training but is capable of higher final performance after attenuation of the base policy. As such, we understand 
α
-RPO as a form of guided exploration which helps to bootstrap DRL learning.

V-A2Lap Results
Table I summarizes the performance of 
α
-RPO against the baselines. 
α
-RPO consistently outperforms all other methods, achieving the lowest average total race time of 
46.24
 
s
 on training and 
47.11
 
s
 on unseen test tracks. Notably, 
α
-RPO demonstrates superior generalization capabilities compared to standard RPL. While standard RPL degrades significantly on unseen tracks to an average of 
58.03
 
s
 with 
0.22
 
 collisions per lap, 
α
-RPO maintains robust performance with zero collisions. Furthermore, the maximum velocity indicates that 
α
-RPO races closer to the physical limit, reaching the highest average max speed of 
5.41
 
m
 
s
−
1
. While the BC+DRL method has learned to prevent all collisions during training, the agent shows lower generalization capabilities than 
α
-RPO. On our own real-world-based racetrack, Munich, 
α
-RPO improves lap times by over 
12
 
%
 compared to Stanley, indicating strong potential for effective sim-to-real transfer.

Refer to caption
(a)Stanley (magenta) against 
α
-RPO (green) on the New York racetrack (training).
Refer to caption
(b)DRL (orange) against 
α
-RPO (green) on the Toronto racetrack (testing).
Refer to caption
(c)DRL (orange) against 
α
-RPO (green) on the Munich racetrack (testing).
Figure 4:Qualitative comparison of trajectories (top) and speed profiles (bottom) on three racetracks, showing a single flying lap. Markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
V-BAblation Studies
We validate our design choices through detailed ablations, focusing on the progress return as performance measure.

• Figure 3(a) confirms the necessity of our synchronization trick; it stabilizes training and is a key contribution of 
α
-RPO. The effectiveness of leveraging the importance sampling (IS) term in (1) to reduce the bias when changing the attenuation factor is even more apparent when setting 
α
init
=
0
. Here, the residual network’s scale also changes continuously during the attenuation phase, leading to substantial instability without synchronization.
• Figure 3(b) demonstrates that shorter attenuation schedules are advantageous: the longer the attenuation, the closer the agent’s performance to standard RPL.
• The architectural analysis in Figure 3(c) identifies the fusion block’s LayerNorm for feature normalization as a vital component. Using a SpatialSoftmax layer [8] also has advantages: it reduces the feature space and total number of parameters compared to Flatten, but performs better than AveragePooling [27] for feature reduction, presumably due to the centered nature of the observation.
V-CQualitative Analysis of Trajectories
To better understand the performance gains, we analyze the resulting trajectories and speed profiles on three representative maps in the following. It is apparent from Figure 4(a) that the racing line used for the Stanley controller is based on minimum-curvature optimization. The learned trajectory of 
α
-RPO follows a similar shape; however, the path length is substantially shortened in several sections by following the inner wall more closely for a straighter path. As seen at 
+
 marked section, this behavior allows the agent to achieve a higher maximum speed exceeding 
5
 
m
 
s
−
1
.

Figure 4(b) and 4(c) compare 
α
-RPO against the DRL baseline on unseen test tracks. On the Toronto racetrack, DRL cannot find the line that cuts corners as aggressively as 
α
-RPO does. The speed profile shows that 
α
-RPO can accelerate to higher speeds while braking harder, resulting in the significant lap-time reduction. Similar behavior is evident on the Munich track, where 
α
-RPO brakes harder at the curve with minimum speed, which allows the agent to turn in harder, thus having a straighter line to accelerate out of the corner.

TABLE II:Results for fine-tuned agents of the single best training seed, denoted by *. Fine-tuning continues training only on the specific racetrack for a further 0.5 M interaction steps.
Racetrack	Total race time in s [
↓
]
DRL	DRL*	
α
-RPO	
α
-RPO*
Toronto	59.95	59.37	54.90	52.49
Madrid	50.30	47.40	46.59	43.41
Munich	31.23	29.43	28.52	26.35
V-DFine-Tuning on Single Racetracks
We explore the capabilities of 
α
-RPO agents to fine-tune on a single new racetrack after initial training focused on generalization across the 15 training maps. Such fine-tuning is highly relevant to real-world racing in Roboracer competitions, as it allows for pre-training an agent that is then fine-tuned once the competition’s racetrack is accessible. We conduct the fine-tuning by continuing training for 0.5M interaction steps on a single racetrack3. The results in Table II substantiate that single-track fine-tuning on new maps leads to a meaningful performance increase; however, DRL still lags behind 
α
-RPO.

Refer to caption
(a)Counterclockwise direction, without obstacle.
Refer to caption
(b)Clockwise direction with two obstacles placed in the top section.
Figure 5:Real-world trajectories of 
α
-RPO on the Munich racetrack for 5 laps (top), including a varaition with two obstacles placed; current speed shown as color bar. Positions are estimated offline from rosbag data using SLAM. The agent’s actions command (cmd) and measured speed (meas.) are also shown (bottom). Markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
V-EReal World Experiments
V-E1Deployment
The design of 
α
-RPO offers significant advantages for real-world deployment, as only a standalone DNN is required. This case allows for very low inference times [10, 29] and removes the need for complex system integration with the base policy. Our Roboracer’s onboard embedded board is an NVIDIA Jetson Orin Nano Super, which enables efficient DNN acceleration via GPU cores. During deployment of our 
α
-RPO agent on the Roboracer car, we measure average inference latencies of 3.5 \unitms, including the full LiDAR preprocessing and ROS2-based topic publishing stack. In contrast, a well-optimized localization-based stack is reported by Baumann et al. [2] with an average of 7.5 \unitms, even if running on an Intel i5-10210U. Moreover, 
α
-RPO enables a form of privileged learning since we do not need to deploy the Stanley controller that was used as base policy; RPL and hybrid approaches [10] would still include heavy computational overhead due to the required localization.

V-E2Zero-Shot Real-World Transfer
We visualize recorded real-world trajectories in Figure 5(a), where we tested an agent on our own Munich racetrack. Although Munich was not used during training, our 
α
-RPO successfully bridges the sim-to-real gap and generalizes to this new racetrack. It can be seen that the agent consistently chooses the same trajectory, following the inside wall closely. The measured real-world racing results are shown in Table III. Compared to simulated results, 
α
-RPO achieves a similarly high maximum speed of approx. 
5.0
 
m
 
s
−
1
 during real-world deployment, but the average single lap duration increases by approx. 
0.4
 
s
.

We stress the robustness of 
α
-RPO in Figure 5(b), placing two static obstacles on the racetrack. The agent adjusts its trajectory smoothly to avoid a collision with the obstacle. While these results demonstrate robustness of the 
α
-RPO agent, they indicate a certain degree of simulation mismatch; for example, there is motor stuttering during the start-up in the first 
1.5
 
s
, requiring the agent to brake hard in this corner. In general, the figures highlight that driving behavior and collision avoidance are consistent and repeatable. Please find the video material of these experiments in the Supplementary.

TABLE III:Real-world lap times on the Munich track, using the model corresponding to the best seed of each method. Finish times cover races with 5 full laps. Reported values are estimated offline from rosbag data.
Metric	Method
FTG	DRL	
α
-RPO	
α
-RPO*
Finishing time in \unit [
↓
]	40.2	34.4	30.5	28.1
Difference to simulation in \unit [
↓
]	+2.1	+3.2	+2.0	+1.7
Maximum speed in \unit\per[
↑
]	3.1	4.8	5.0	5.4
VILimitations and Future Work
Unlike RPL approaches that use a base policy to provide safety guarantees [5], 
α
-RPO yields a non-verifiable neural policy. While our results support this standalone deployment, the agent forfeits the explicit, verifiable constraints inherent in classical control, hindering formal verification. Additionally, our simulation parameters were empirically calibrated rather than validated via rigorous system identification. Although zero-shot transfer was successful, unmodeled dynamic effects seemingly still hinder performance at the limits of handling. Since our fine-tuning experiment assessed strong effectiveness, we envision an online, real-world fine-tuning procedure for future work. Furthermore, 
α
-RPO may remain sensitive to the quality of the base policy and the linear attenuation schedule of 
α
. An ablation should aim to better understand this relation by testing various base policies and schedules. Eventually, future work should extend the usage of 
α
-RPO to other robotic control domains to assess its broader applicability.

VIIConclusion
This work introduces 
α
-RPO, an extension of the popular RPL training paradigm. In contrast to classical RPL, our proposed method progressively attenuates the base policy during training, thereby improving performance by removing the ambiguity between the base and residual policies. We build an autonomous racing methodology upon 
α
-RPO for 1:10-scaled autonomous racing to evaluate 
α
-RPO under challenging conditions. In both simulation and zero-shot real-world transfer to Roboracer cars, 
α
-RPO achieves robust, competitive racing behavior. We confirm that our proposed synchronization trick substantially stabilizes training. Moreover, our results demonstrate 
α
-RPO’s practicality for real-world robotic deployment as 
α
-RPO yields a standalone neural policy after training, which enables simplified, efficient real-world deployment with low inference time.

Acknowledgments
Marco Caccamo was supported by an Alexander von Humboldt Professorship endowed by the German Federal Ministry of Education and Research.

References
[1]M. Barekatain, R. Yonetani, and M. Hamaya (2021)MULTIPOLAR: multi-source policy aggregation for transfer reinforcement learning between diverse environmental dynamics.In Int. Conf. on Artificial Intelligence,pp. 3108–3116.Cited by: §I.
[2]N. Baumann, E. Ghignone, J. Kühne, N. Bastuck, J. Becker, N. Imholz, T. Kränzlin, T. Y. Lim, M. Lötscher, L. Schwarzenbach, et al. (2025)ForzaETH race stack—scaled autonomous head-to-head racing on fully commercial off-the-shelf hardware.Journal of Field Robotics 42 (4), pp. 1037–1079.Cited by: §I, §V-E1.
[3]J. Betz, H. Zheng, A. Liniger, U. Rosolia, P. Karle, M. Behl, V. Krovi, and R. Mangharam (2022)Autonomous vehicles on the edge: a survey on autonomous vehicle racing.IEEE Open Journal of Intelligent Transportation Systems 3, pp. 458–488.Cited by: §I.
[4]J. Burkardt (2014)The truncated normal distribution.Department of Scientific Computing Website, Florida State University 1 (35), pp. 58.Cited by: §II-B.
[5]H. Cao, Y. Mao, L. Sha, and M. Caccamo (2024)Physics-regulated deep reinforcement learning: invariant embeddings.In Int. Conf. on Learning Representations,Cited by: §VI.
[6]B. D. Evans, R. Trumpp, M. Caccamo, F. Jahncke, J. Betz, H. W. Jordaan, and H. A. Engelbrecht (2024)Unifying f1tenth autonomous racing: survey, methods and benchmarks.arXiv preprint arXiv:2402.18558.Cited by: §I, §IV.
[7]B. Evans, H. A. Engelbrecht, and H. W. Jordaan (2021)Learning the subsystem of local planning for autonomous racing.In Int. Conf. on Robotics and Automation,pp. 601–606.Cited by: §I.
[8]C. Finn, X. Y. Tan, Y. Duan, T. Darrell, S. Levine, and P. Abbeel (2016)Deep spatial autoencoders for visuomotor learning.In Int. Conf. on Robotics and Automation,pp. 512–519.Cited by: §D-B, §IV-B4, 3rd item.
[9]E. Ghignone, N. Baumann, C. Hu, J. Wang, L. Xie, A. Carron, and M. Magno (2025)RLPP: a residual method for zero-shot real-world autonomous racing on scaled platforms.In Int. Conf. on Robotics and Automation,Vol. , pp. 16664–16670.Cited by: §I, §II-B, §II-C.
[10]E. Ghignone, N. Baumann, and M. Magno (2024)TC-driver: a trajectory-conditioned reinforcement learning approach to zero-shot autonomous racing.IEEE Transactions on Field Robotics 1 (), pp. 527–536.Cited by: §V-E1.
[11]B. Hildisch, E. Ghignone, N. Baumann, C. Hu, A. Carron, and M. Magno (2025)Drive fast, learn faster: On-board RL for high performance autonomous racing.Reinforcement Learning Journal 6, pp. 829–861.Cited by: §I.
[12]Z. Huang, H. Yuan, Y. Fu, and Z. Lu (2025)Efficient residual learning with mixture-of-experts for universal dexterous grasping.In Int. Conf. on Learning Representations,Cited by: §I, §I.
[13]T. Johannink, S. Bahl, A. Nair, J. Luo, A. Kumar, M. Loskyll, J. A. Ojea, E. Solowjow, and S. Levine (2019)Residual reinforcement learning for robot control.In Int. Conf. on Robotics and Automation,pp. 6023–6029.Cited by: §I, §II-B.
[14]Z. Li, X. Cheng, X. B. Peng, P. Abbeel, S. Levine, G. Berseth, and K. Sreenath (2021)Reinforcement learning for robust parameterized locomotion control of bipedal robots.In Int. Conf. on Robotics and Automation,pp. 2811–2817.Cited by: §I.
[15]V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, et al. (2015)Human-level control through deep reinforcement learning.nature 518 (7540), pp. 529–533.Cited by: §I.
[16]M. Nakhaei, A. Scannell, and J. Pajarinen (2024)Residual learning and context encoding for adaptive offline-to-online reinforcement learning.In 6th Annual Learning for Dynamics & Control Conference,pp. 1107–1121.Cited by: §I.
[17]M. O’Kelly, H. Zheng, D. Karthik, and R. Mangharam (2020)F1TENTH: an open-source evaluation environment for continuous control and reinforcement learning.In NeurIPS 2019 Competition and Demonstration Track,pp. 77–89.Cited by: §I, §IV-A2, §IV.
[18]H. Pacejka and I. Besselink (1997)Magic formula tyre model with transient properties.Vehicle system dynamics 27 (S1), pp. 234–249.Cited by: §A-B2, §II-C.
[19]J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov (2017)Proximal policy optimization algorithms.arXiv preprint arXiv:1707.06347v2.Cited by: §I, §II-A.
[20]V. Sezer and M. Gokasan (2012)A novel obstacle avoidance algorithm:“follow the gap method”.Robotics and Autonomous Systems 60 (9), pp. 1123–1134.Cited by: §I, §II-D.
[21]T. Silver, K. Allen, J. Tenenbaum, and L. Kaelbling (2018)Residual policy learning.arXiv preprint arXiv:1812.06298.Cited by: §I, §II-B.
[22]K. Stachowicz, D. Shah, A. Bhorkar, I. Kostrikov, and S. Levine (2023)Fastrlap: a system for learning high-speed driving via deep rl and autonomous practicing.In Conf. on Robot Learning,pp. 3100–3111.Cited by: §I.
[23]C. Tang, B. Abbatematteo, J. Hu, R. Chandra, R. Martín-Martín, and P. Stone (2025)Deep reinforcement learning for robotics: a survey of real-world successes.In Proc. of the AAAI Conference on Artificial Intelligence (AAAI),Vol. 39, pp. 28694–28698.Cited by: §I.
[24]S. Thrun, M. Montemerlo, H. Dahlkamp, D. Stavens, A. Aron, J. Diebel, P. Fong, J. Gale, M. Halpenny, G. Hoffmann, et al. (2006)Stanley: the robot that won the darpa grand challenge.Journal of Field Robotics 23 (9), pp. 661–692.Cited by: §II-D.
[25]R. Trumpp, D. Hoornaert, and M. Caccamo (2023)Residual policy learning for vehicle control of autonomous racing cars.In IEEE Intelligent Vehicles Symposium,pp. 1–6.Cited by: §I, §I, §II-B.
[26]R. Trumpp, E. Javanmardi, J. Nakazato, M. Tsukada, and M. Caccamo (2024)Racemop: mapless online path planning for multi-agent autonomous racing using residual policy learning.In Int. Conf. on Intelligent Robots and Systems,pp. 8449–8456.Cited by: §I, §I, §II-B, §IV-B.
[27]R. Trumpp, A. Schäfftlein, M. Theile, and M. Caccamo (2025)Impoola: The power of average pooling for image-based deep reinforcement learning.Reinforcement Learning Journal 6, pp. 1025–1047.Cited by: §D-B, 3rd item.
[28]J. Xing, A. Romero, L. Bauersfeld, and D. Scaramuzza (2025)Bootstrapping reinforcement learning with imitation for vision-based agile flight.In Conf. on Robot Learning,pp. 2542–2556.Cited by: §I.
[29]M. M. Zarrar, Q. Weng, B. Yerjan, A. Soyyigit, and H. Yun (2024)TinyLidarNet: 2d lidar-based end-to-end deep learning model for f1tenth autonomous racing.In Int. Conf. on Intelligent Robots and Systems,pp. 2878–2884.Cited by: §I, §V-E1.
[30]R. Zhang, J. Hou, G. Chen, Z. Li, J. Chen, and A. Knoll (2022)Residual policy learning facilitates efficient model-free autonomous racing.IEEE Robotics and Automation Letters 7 (4), pp. 11625–11632.Cited by: §I, §I.
[31]R. Zhang, D. Zhang, and M. W. Mueller (2025)Proxfly: robust control for close proximity quadcopter flight via residual reinforcement learning.In Int. Conf. on Robotics and Automation,pp. 13683–13689.Cited by: §I.
Appendix AReproducability
A-ATraining Hyperparameter
TABLE IV:Hyperparameters for PPO backend as used in AR-PO, RPL, and DRL.
Training Hyperparameter
Total steps	2.5e6	Discount 
γ
0.99
Learning rate (LR)	1.5e-4	GAE 
λ
0.95
LR schedule	
cos
Value coefficient	0.5
Trajectory length	1024	Max. gradient norm	0.5
Clip 
ϵ
 	0.2	Update epochs	5
Batch size	512	Initial 
log
⁡
σ
R
,
θ
-1.0
Initial entropy	0.01	Final entropy	0.0
Entropy decay	linear		
A-BSimulation Parameters
A-B1Vehicle Model
Parameters for the vehicle model in Table V are estimated from real-world Roboracer cars.

TABLE V:Simulation parameters for the single-track vehicle model.
Vehicle Parameter
Vehicle mass in \unit 	3.3	Inertia in \unit□	0.0627
Vehicle width in \unit 	0.27	Vehicle length in \unit	0.51
Distance front axle in \unit 	0.1625	Distance rear axle in \unit	0.1625
CG height in \unit 	0.02	Steering angle in \unit	
±
0.45
Max. velocity in \unit\per 	8.0	Min. velocity in \unit\per	0.0
Max. acceleration in \unit\per□	
4.9
Max. braking in \unit\per□	-
3.7
Steering velocity in \unit\per 	
±
3.2
Lidar range in \unit	10.0
Lidar points	1081	Lidar FOV in \unit	270
LiDAR frequency in \unit 	40	Control frequency in \unit	40
A-B2Tire Model
Pacejka and Besselink [18]’s Magic Tire formula uses four coefficients for capturing nonlinear tire behavior. The parameter 
B
 controls the stiffness, 
C
 shapes the curve, 
D
 scales the peak force (normalized), and 
E
 governs the transition from linear to saturation behavior. The friction coefficient 
μ
 scales the forces accordingly. Given the vehicle parameters and corresponding normal forces, a rendering of the lateral tire forces for the coefficients in Table VI is shown in Figure 6.

TABLE VI:Pacejka tire model parameters.
Parameter Values
μ
0.5		
B
f
5.5	
B
r
6.5
C
f
1.5	
C
r
1.5
D
f
1.0	
D
r
1.0
E
f
0.1	
E
r
0.1
[Uncaptioned image]
Figure 6:Tire lateral forces over slip angle using Pacejka model.
A-CSoftware
We list critical software with versions and used open-source repositories here:

• Python packages
– Machine Learning: torch==2.9.0, torchrl==0.10.0
– Others: NumPy==2.2.6, gymnasium==0.29.1
• Simulator: https://github.com/raphajaner/TUM_FTRT_simulator
• Trajectory planning: https://github.com/TUMFTM/global_racetrajectory_optimization
Appendix BRacetracks
Figure 7:Visualization of the synthetically-generated racetracks used in this work. The shape is inspired by real-world Roboracer competition, including various challenging curvy and high-speed sections. Each racetrack’s width varies between a plus-or-minus 
±
20
 
%
 of the mean width, which is randomly selected between 
1.5
 
m
 and 
1.8
 
m
. The racetracks are named after famous cities from around the globe; however, there is no actual affiliation with the names. The last row shows the 5 racetracks only used for testing purposes and are not used for training.
Refer to caption
Figure 8:Visualization of the Munich racetrack, based on a SLAM mapping of our real-world testbed.
Refer to caption
Appendix CExtended Material for Experiments
C-AExtended Race Results
TABLE VII:Results for simulated results, showing all 15 training and 6 testing maps. The Munich racetrack is an SLAM mapping of our real-world racetrack. A race finishes when 5 laps are completed. The best average results are highlighted in bold. The acronym BCD stands for BC+DRL, and DSSL is short for the DRL w/ SLL method. Note that due to numerical precision, average results can show zero collisions even when there are collisions on specific racetracks.
Racetrack	Total race time 
[
↓
]
Collisions per lap 
[
↓
]
Max. speed 
[
↑
]
FTG	Stanley	DRL	BCD	DSSL	RPL	
α
-RPO	FTG	Stanley	DRL	BCD	DSSL	RPL	
α
-RPO	FTG	Stanley	DRL	BCD	DSSL	RPL	
α
-RPO
Train
 	
Abu Dhabi
67.54	50.41	48.50	46.29	49.55	48.16	44.02	0.00	0.00	0.03	0.00	0.01	0.09	0.00	4.32	5.06	4.81	4.72	4.83	5.15	5.15
Beijing
 	70.03	61.03	57.94	52.92	53.86	55.54	50.28	0.00	0.00	0.19	0.02	0.00	0.00	0.00	4.82	4.55	4.90	4.79	4.91	4.90	5.17
Berlin
 	75.32	63.49	58.59	57.10	57.83	60.17	54.81	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.43	4.97	5.08	4.92	4.87	5.01	5.28
Cape Town
 	72.64	57.25	51.88	51.19	52.39	51.95	49.15	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.98	4.69	5.01	4.88	4.93	4.94	5.28
London
 	71.04	55.72	55.73	50.05	51.25	52.57	47.58	0.00	0.00	0.20	0.00	0.00	0.04	0.00	5.03	4.81	5.00	4.84	4.96	5.10	5.29
Los Angeles
 	77.14	66.45	57.63	57.24	58.41	60.19	54.96	0.00	0.00	0.00	0.00	0.00	0.00	0.00	5.07	4.63	5.12	4.94	5.01	5.03	5.41
Mexico City
 	55.78	41.15	37.51	37.54	38.15	37.78	35.53	0.04	0.00	0.00	0.00	0.00	0.00	0.00	4.78	5.21	5.10	4.92	5.02	5.37	5.50
New York
 	71.88	63.08	54.49	54.00	55.09	56.17	51.95	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.58	4.45	5.08	4.95	5.02	4.89	5.34
Paris
 	51.40	39.74	41.08	35.88	36.68	35.78	34.13	0.00	0.00	0.19	0.00	0.00	0.00	0.00	4.48	5.32	5.25	5.00	5.03	5.41	5.50
Rome
 	73.55	52.90	48.20	48.09	48.98	48.99	45.61	0.12	0.00	0.00	0.00	0.00	0.00	0.00	5.16	5.37	5.23	4.96	5.05	5.42	5.59
Sao Paulo
 	71.34	57.90	53.01	51.82	52.71	55.63	49.80	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.44	5.35	5.20	5.07	5.00	5.23	5.53
Shanghai
 	64.94	48.34	46.88	46.46	46.60	46.63	44.89	0.00	0.00	0.01	0.00	0.00	0.00	0.00	4.32	5.08	5.19	5.00	5.07	5.30	5.55
Singapore
 	66.27	50.25	47.16	46.47	46.77	48.12	44.58	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.23	5.43	5.13	4.97	5.06	4.94	5.50
Sydney
 	55.95	44.52	40.18	40.16	40.90	40.43	38.37	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.94	4.98	5.23	4.91	4.98	5.38	5.44
Tokyo
 	71.32	55.53	49.98	49.46	50.93	49.53	47.96	0.06	0.00	0.00	0.00	0.00	0.00	0.00	4.87	5.14	5.25	5.02	5.06	5.51	5.58
Average Train
67.74	53.85	49.92	48.31	49.34	49.84	46.24	0.01	0.00	0.04	0.00	0.00	0.01	0.00	4.70	5.00	5.10	4.93	4.99	5.17	5.41
Test
 	
Buenos Aires
67.29	52.33	49.79	49.09	49.33	50.30	47.30	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.40	4.85	4.90	4.86	4.93	4.88	5.24
Istanbul
 	69.62	52.27	48.15	53.01	49.22	86.42	45.86	0.00	0.00	0.00	0.19	0.00	1.24	0.00	4.48	5.32	4.95	4.82	4.97	5.30	5.29
Madrid
 	66.91	53.51	49.66	49.09	49.60	50.87	47.28	0.00	0.00	0.00	0.00	0.00	0.00	0.00	4.97	4.46	5.03	4.88	4.89	4.79	5.32
Seoul
 	77.78	65.95	61.57	59.96	60.77	65.19	57.76	0.00	0.00	0.00	0.00	0.00	0.08	0.00	4.94	5.03	5.21	5.00	5.06	5.10	5.43
Toronto
 	76.31	65.20	59.63	57.92	58.64	62.67	55.58	0.00	0.00	0.00	0.00	0.00	0.00	0.00	5.18	4.60	5.16	4.95	5.04	4.95	5.35
Munich
 	38.10	32.77	41.87	33.60	30.15	32.71	28.91	0.00	0.00	0.41	0.14	0.00	0.01	0.00	3.41	4.29	4.69	4.70	4.70	4.46	4.92
Average Test
66.00	53.67	51.78	50.44	49.62	58.03	47.11	0.00	0.00	0.07	0.06	0.00	0.22	0.00	4.57	4.76	4.99	4.87	4.93	4.92	5.26
C-BFurther Trajectories
Refer to caption
(a)
α
-RPO (green) against Stanley (magenta) on the Abu Dhabi racetrack (training).
Refer to caption
(b)
α
-RPO (green) against DRL (orange) on the Cape Town racetrack (training).
Refer to caption
(c)
α
-RPO (green) against RPL (blue) on the Los Angeles racetrack (training).
Figure 9:Qualitative comparison of trajectories and speed profiles on three training racetracks of 
α
-RPO against Stanley (left), DRL (mid), and RPL (right). A single flying lap is shown, where markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
Refer to caption
(a)
α
-RPO (green) against Stanley (magenta) on the Istanbul racetrack (training).
Refer to caption
(b)
α
-RPO (green) against DRL (orange) on the Madrid racetrack (training).
Refer to caption
(c)
α
-RPO (green) against RPL (blue) on the Seoul racetrack (testing).
Figure 10:Qualitative comparison of trajectories and speed profiles on three testing racetracks of 
α
-RPO against Stanley (left), DRL (mid), and RPL (right). A single flying lap is shown, where markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
C-CFurther Real-World Trajectories
Refer to caption
(a)Real-world trajectories for FTG agent.
Refer to caption
(b)Real-world trajectories for DRL agent.
Figure 11:Real-world trajectories for FTG (left) and DRL (right) agents on the Munich racetrack for 5 laps; current speed shown as color bar. Positions are estimated offline from rosbag data using SLAM. The agent’s actions command (cmd) and measured speed (meas.) are also shown. Markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
C-DFinetuning Comparison
Refer to caption
(a)Comparison of simulated trajectory for 
α
-RPO and the corresponding finetuned 
α
-RPO* agent.
Refer to caption
(b)Real-world trajectories for finetuned 
α
-RPO* agent.
Figure 12:Trajectories on the Munich racetrack for 5 laps, comparing the 
α
-RPO agent to the finetuned 
α
-RPO* version in simulation (left) and showing its real-world behavior (right). It can be seen that 
α
-RPO* shows superior performance, particularly in the left-right section at the top, by cutting it straight with higher speed. The real-world trajectory shows the current speed as a color bar; positions are estimated offline from rosbag data using SLAM. The agent’s actions command (cmd) and measured speed (meas.) are also shown. Markers indicate a specific POI on the racetracks: 
+
 marks a high-speed section (red), 
−
 indicates the section with minimal speed (blue), while 
F
 is the finish line (yellow).
Appendix DNeural Network Design
D-AArchitecture
In this work, we employ a DNN architecture based on a shared encoder structure but with separate heads for the residual network 
f
θ
 and critic network 
f
ϕ
, totaling 344,357 trainable parameters; see Table VIII for parameter counts per layer.

The architecture processes the downsampled LiDAR scan 
L
t
′
∈
[
0
,
1
]
512
 and the normalized vehicle state 
s
t
′
, which is a subset of 
s
t
 excluding 
L
t
, separately, and then fuses their embeddings. The LidarEncoder processes 
L
t
′
 via a stack of five Conv1d layers, each with a kernel size of 3 and a stride of 2. To extract a compact feature representation from the resulting feature maps, we apply an AdaptiveSpatialSoftmax1d layer with 
K
=
4
 keypoints; see Section D-B. The resulting reduced feature vector is followed by a Linear projection, yielding the final LiDAR embedding 
z
t
∈
ℝ
128
. Parallel to this, the vehicle state is encoded by the StateEncoder, consisting of two stacked Linear layers, to produce the state embedding 
h
t
∈
ℝ
128
. These embeddings, 
z
t
 and 
h
t
, are concatenated and refined within the FusionBlock via LayerNorm normalization followed by a Linear layer to fuse them to the final embedding 
z
t
′
. This fused feature vector serves as the input to three independent fully-connected heads that build the residual network 
f
θ
 and critic network 
f
ϕ
. The PolicyHead and the LogStdHead feature both a hidden dimension of 256, while the CriticHead has a higher hidden dimension of 512 for increased descriptive capacity.

Refer to caption
Figure 13:Proposed DNN architecture. The input to the LidarEncoder is the stacked, processed LiDAR observations 
L
t
′
, and the StateEncoder input is the normalized vehicle state 
s
t
′
, which is the subset of 
s
t
 without 
L
t
. The FusionBlock outputs the embeddings 
z
t
′
, which are fed into the three independent heads: PolicyHead, LogStdHead, and CriticHead.
D-BAdaptive SpatialSoftmax1d Layer
To efficiently transition from high-dimensional 1D sensor features to a compact state representation, we employ an adaptive SpatialSoftmax1d layer. This mechanism adapts the deep spatial autoencoder architecture [8] to 1D sequence data, serving as a learnable, geometry-preserving alternative to adaptive AveragePooling, which has recently shown great promise to improve generalization in visual DRL [27]. Unlike standard pooling, which degrades or even removes spatial information, or flattening, which results in a large feature vector, this layer reduces the feature space while retaining topological structure.

The adaptive SpatialSoftmax(K) layer compresses a feature map 
X
∈
ℝ
C
×
L
 of arbitrary length 
L
 into a compact, fixed set of 
K
 spatial keypoints for each of the 
C
 channels. The input sequence is first partitioned into 
K
 equal-length segments. For each channel 
c
 and segment 
k
, we compute a local probability distribution 
P
c
,
k
 over the segment’s domain by applying a softmax function

P
c
,
k
​
(
i
)
=
exp
⁡
(
X
c
,
k
,
i
/
T
)
∑
j
exp
⁡
(
X
c
,
k
,
j
/
T
)
,
(11)
where the temperature is typically set to 
T
=
1
. We then compute the expected 1D position 
x
^
c
,
k
 within the segment’s local coordinate frame

x
^
c
,
k
=
∑
i
ξ
i
⋅
P
c
,
k
​
(
i
)
(12)
where 
ξ
∈
ℝ
L
/
K
 is a fixed linear coordinate grid linearly spaced in the interval 
[
−
1
,
1
]
, representing the normalized position within any given segment. The computed scalar keypoints 
x
^
c
,
k
 for all channels 
c
∈
{
1
,
…
,
C
}
 and segments 
k
∈
{
1
,
…
,
K
}
 are concatenated to form the final output tensor 
X
^
∈
ℝ
C
×
K
. As such, the SpatialSoftmax(K) layer leads to a reduction of the feature space by a factor of 
L
/
K
.

D-CParameter Counts
TABLE VIII:Summary with parameters counts per layer of the DNN model.
Layer Type	Parameter Count	%	Kernel	Input Size	Output Size
⌞
 Encoder 	–	–	–	[B, 4, 1081]	[B, 128]
    
⌞
 LidarPreprocessor	–	–	–	[B, 4, 1081]	[B, 4, 512]
      
⌞
 AvgPool1d	–	–	[2]	[B, 4, 1024]	[B, 4, 512]
    
⌞
 LidarEncoder	–	–	–	[B, 4, 512]	[B, 128]
      
⌞
 Conv1d	416	0.12%	[3]	[B, 4, 512]	[B, 32, 256]
      
⌞
 SiLU	–	–	–	[B, 32, 256]	[B, 32, 256]
      
⌞
 Conv1d	6,208	1.80%	[3]	[B, 32, 256]	[B, 64, 128]
      
⌞
 SiLU	–	–	–	[B, 64, 128]	[B, 64, 128]
      
⌞
 Conv1d	12,352	3.59%	[3]	[B, 64, 128]	[B, 64, 64]
      
⌞
 SiLU	–	–	–	[B, 64, 64]	[B, 64, 64]
      
⌞
 Conv1d	24,704	7.17%	[3]	[B, 64, 64]	[B, 128, 32]
      
⌞
 SiLU	–	–	–	[B, 128, 32]	[B, 128, 32]
      
⌞
 Conv1d	49,280	14.31%	[3]	[B, 128, 32]	[B, 128, 16]
      
⌞
 AdaptSpatSoftmax1D	–	–	–	[B, 128, 16]	[B, 128, 4]
      
⌞
 Flatten	–	–	–	[B, 128, 4]	[B, 512]
      
⌞
 Linear	65,664	19.07%	–	[B, 512]	[B, 128]
    
⌞
 StateEncoder	–	–	–	[B, 16]	[B, 128]
      
⌞
 Linear	2,176	0.63%	–	[B, 16]	[B, 128]
      
⌞
 SiLU	–	–	–	[B, 128]	[B, 128]
      
⌞
 Linear	16,512	4.80%	–	[B, 128]	[B, 128]
    
⌞
 FusionBlock	–	–	–	[B, 128]	[B, 128]
      
⌞
 LayerNorm	512	0.15%	–	[B, 256]	[B, 256]
      
⌞
 Linear	32,896	9.55%	–	[B, 256]	[B, 128]
⌞
 CriticHead 	–	–	–	[B, 128]	[B, 1]
      
⌞
 Linear	66,048	19.18%	–	[B, 128]	[B, 512]
      
⌞
 SiLU	–	–	–	[B, 512]	[B, 512]
      
⌞
 Linear	513	0.15%	–	[B, 512]	[B, 1]
⌞
 PolicyHead 	–	–	–	[B, 128]	[B, 2]
      
⌞
 Linear	33,024	9.59%	–	[B, 128]	[B, 256]
      
⌞
 SiLU	–	–	–	[B, 256]	[B, 256]
      
⌞
 Linear	514	0.15%	–	[B, 256]	[B, 2]
⌞
 LogStdHead 	–	–	–	[B, 128]	[B, 2]
      
⌞
 Linear	33,024	9.59%	–	[B, 128]	[B, 256]
      
⌞
 SiLU	–	–	–	[B, 256]	[B, 256]
      
⌞
 Linear	514	0.15%	–	[B, 256]	[B, 2]
Total parameters: 344,357				




We gratefully acknowledge support from our major funders, member institutions, and all contributors.
About
·
Help
·
Contact
·
Subscribe
·
Copyright
·
Privacy
·
Accessibility
·
Operational Status(opens in new tab)
Major funding support from
Simons Foundation
Simons Foundation International
Schmidt Sciences
