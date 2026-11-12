# Project O.V.E.R.B.O.A.R.D: Strategic Direction Evaluation & Technical Roadmap

**Date:** 2026-11-12  
**Milestone:** Milestone 1 — Project Direction Evaluation & Roadmap  
**Scope:** Architecture, Core Solver, Reachability Verification, System Identification, Deployment Safety, Browser Studio, and Prioritized Roadmap  
**Status:** Complete Technical Evaluation & Actionable Roadmap Document  

---

## Table of Contents

1. [Executive Summary & Direction Assessment](#1-executive-summary--direction-assessment)
   - 1.1 [Executive Verdict](#11-executive-verdict)
   - 1.2 [Core Identity & Fundamental Constraints](#12-core-identity--fundamental-constraints)
   - 1.3 [The Objective Hierarchy: Spread First, Then Time, Then Pose Error](#13-the-objective-hierarchy-spread-first-then-time-then-pose-error)
2. [Direction Evaluation vs. Stated Goals (Requirement R1)](#2-direction-evaluation-vs-stated-goals-requirement-r1)
   - 2.1 [The Primary Goal: Reference Engineering & The 3 Classes of Failure](#21-the-primary-goal-reference-engineering--the-3-classes-of-failure)
     - 2.1.1 [Environmental Contact Taxonomy: The Three Physical Contact Classes](#211-environmental-contact-taxonomy-the-three-physical-contact-classes)
     - 2.1.2 [Decoupled 1D Controllers vs. 2D Reference Tracking: Why Standard FLL Scripts Drift](#212-decoupled-1d-controllers-vs-2d-reference-tracking-why-standard-fll-scripts-drift)
   - 2.2 [The Secondary Goal: "Uncalibrated-to-Deployed" Vision vs. Codebase Reality](#22-the-secondary-goal-uncalibrated-to-deployed-vision-vs-codebase-reality)
   - 2.3 [Architectural Evolution: What Succeeded vs. Empirical Pruning](#23-architectural-evolution-what-succeeded-vs-empirical-pruning)
   - 2.4 [Safety, Verification & Honesty Contracts](#24-safety-verification--honesty-contracts)
3. [Codebase State & Operational Health](#3-codebase-state--operational-health)
   - 3.1 [Core Solver & Verification Pipeline Health](#31-core-solver--verification-pipeline-health)
   - 3.2 [System Identification, Hardware Deployment & Studio UI](#32-system-identification-hardware-deployment--studio-ui)
   - 3.3 [Testing Infrastructure, Caching & CI Ecosystem](#33-testing-infrastructure-caching--ci-ecosystem)
4. [Prioritized Next Steps Roadmap (Requirement R2)](#4-prioritized-next-steps-roadmap-requirement-r2)
   - 4.1 [Roadmap Summary Matrix](#41-roadmap-summary-matrix)
   - 4.2 [Phase 1: Immediate Grounding & Technical Debt Retirement (P0 / Near-Term)](#42-phase-1-immediate-grounding--technical-debt-retirement-p0--near-term)
     - 1.1 [Physical Hardware Calibration & Telemetry Grounding (KI-020 / Q9 / Q25)](#11-physical-hardware-calibration--telemetry-grounding-ki-020--q9--q25)
     - 1.2 [Formal Retirement of Ineffective Optimization Levers (`--polish` per Q16)](#12-formal-retirement-of-ineffective-optimization-levers---polish-per-q16)
     - 1.3 [Solver & Verification Pipeline Progress Streaming (KI-060)](#13-solver--verification-pipeline-progress-streaming-ki-060)
     - 1.4 [Test Cache Directory Ignore Patch](#14-test-cache-directory-ignore-patch)
   - 4.3 [Phase 2: Core Solver & Planning Capabilities (P1 / Medium-Term)](#43-phase-2-core-solver--planning-capabilities-p1--medium-term)
     - 2.1 [Native Obstacle Avoidance in CasADi NLP Formulation (KI-061)](#21-native-obstacle-avoidance-in-casadi-nlp-formulation-ki-061)
     - 2.2 [Interactive Studio SysId Wizard, Zero-Tape Calibration & Quick Calibrate Mode (KI-059)](#22-interactive-studio-sysid-wizard-zero-tape-calibration--quick-calibrate-mode-ki-059)
     - 2.3 [Closed-Loop Hub Telemetry Ingestion & In-Situ Mission Profiling (KI-064)](#23-closed-loop-hub-telemetry-ingestion--in-situ-mission-profiling-ki-064)
     - 2.4 [Wall Datum Alignment & Hybrid Reset Maps for Reachability Tube Contraction (Type A Contact)](#24-wall-datum-alignment--hybrid-reset-maps-for-reachability-tube-contraction-type-a-contact)
     - 2.5 [Pybricks DriveBase Script Importer & Dual-1D Controller Reachability Audit (Proposed KI-069)](#25-pybricks-drivebase-script-importer--dual-1d-controller-reachability-audit-proposed-ki-069)
   - 4.4 [Phase 3: Robustness, Analytics & Post-Twin Enhancements (P2 / Long-Term)](#44-phase-3-robustness-analytics--post-twin-enhancements-p2--long-term)
     - 3.1 [Multi-Run Trajectory History & Regression Analytics in Studio (KI-066)](#31-multi-run-trajectory-history--regression-analytics-in-studio-ki-066)
     - 3.2 [Dynamic Battery Voltage Sag & Motor Derating Models (KI-065)](#32-dynamic-battery-voltage-sag--motor-derating-models-ki-065)
     - 3.3 [Cross-Platform CI JAX Reachability Verification](#33-cross-platform-ci-jax-reachability-verification)
     - 3.4 [Standalone App Packaging & One-Button Release Distribution (KI-062)](#34-standalone-app-packaging--one-button-release-distribution-ki-062)
   - 4.5 [Phase 4: Exploratory & Stretch Frontiers (P3 / Stretch)](#45-phase-4-exploratory--stretch-frontiers-p3--stretch)
     - 4.1 [Work Contact & Interaction Zones: Non-Linear Contact Primitives, 3D Load Transfer & DOB Calibration (KI-063 / Type B Contact)](#41-work-contact--interaction-zones-non-linear-contact-primitives-3d-load-transfer--dob-calibration-ki-063--type-b-contact)
     - 4.2 [Left/Right Drivebase Asymmetry Detector from Run Telemetry (KI-067 / Stretch)](#42-leftright-drivebase-asymmetry-detector-from-run-telemetry-ki-067--stretch)
     - 4.3 [Mission Attachment Profiles & Dynamic Geometry Swapping (KI-068 / Stretch)](#43-mission-attachment-profiles--dynamic-geometry-swapping-ki-068--stretch)
     - 4.4 [Adaptive Discretization Mesh & High-Curvature Collocation (Architecture Initiative)](#44-adaptive-discretization-mesh--high-curvature-collocation-architecture-initiative)
     - 4.5 [WebGL 3D Kinematic & Dynamic Simulator in Browser Studio (Studio Plan)](#45-webgl-3d-kinematic--dynamic-simulator-in-browser-studio-studio-plan)
     - 4.6 [Real-Time On-Hub Dynamic Re-planning Feasibility Study (Research Frontier)](#46-real-time-on-hub-dynamic-re-planning-feasibility-study-research-frontier)
     - 4.7 [Legacy DriveBase Script-to-Trajectory Semantic Converter & Optimizer (Proposed KI-070 / Stretch)](#47-legacy-drivebase-script-to-trajectory-semantic-converter--optimizer-proposed-ki-070--stretch)
5. [Conclusion & Strategic Horizon](#5-conclusion--strategic-horizon)

---

## 1. Executive Summary & Direction Assessment

### 1.1 Executive Verdict

Project O.V.E.R.B.O.A.R.D is in a state of high architectural maturity, distinguished by a rare level of empirical discipline and scientific integrity. Over its evolutionary cycle, the project has systematically rejected stochastic, heuristic, and ungrounded optimization methods in favor of deterministic physical modeling, analytical trajectory seeding, nonlinear programming via CasADi/IPOPT, and interval reachability verification via JAX and Immrax.

The repository's directional compass is defined by an uncompromising commitment to **measurement-backed truth**: hypotheses are pre-registered with quantitative falsification criteria, evaluated against multi-mission suites (32 to 40 benchmarks), and ruthlessly pruned when empirical evidence fails to justify their computational overhead or complexity. As a direct result, technical bloat has been aggressively excised, leaving a lean, modular, and mathematically defensible software foundation.

The project stands on the threshold of its ultimate validation. The mathematical and computational formulation on the host (offline planning, reachability analysis, and candidate scoring) is virtually complete. The single largest outstanding frontier is the **physical grounding gap (KI-020)**: transitioning from synthetic test fixtures and WSL2 rigid-body simulator oracles to real-world empirical telemetry collected over Bluetooth Low Energy (BLE) from physical LEGO SPIKE Prime hardware.

### 1.2 Core Identity & Fundamental Constraints

The operational identity of Project O.V.E.R.B.O.A.R.D is framed by extreme low-cost differential-drive robotics operating under strict computational and sensory limitations:

1. **Dead-Reckoned Sensing Solely**: The physical platform (LEGO Technic / SPIKE Prime / MINDSTORMS Robot Inventor) possesses no external motion capture, vision, LiDAR, or ultrasonic localization. Pose tracking relies entirely on internal wheel encoders and a single-axis yaw gyroscope. Consequently, estimated pose is subject to continuous, unobservable drift whenever wheel traction breaks or heading integration lags.
2. **The Asymmetric Compute Divide**:
   $$\text{Compute}_{\text{offline}} = \infty \quad \text{vs.} \quad \text{Compute}_{\text{online}} \approx 20\,\text{ms fixed tick (MicroPython)}$$
   The onboard control loop runs on an embedded ARM microcontroller executing MicroPython at a fixed 50 Hz rate (20 ms sample-and-hold). The hub cannot run nonlinear solvers, Kalman filters, dynamic obstacle avoidance, or online re-planning while driving.
3. **The Offline Reference Invariant**:
   Because the robot cannot think while moving, **precision must be engineered entirely into the offline reference trajectory**. Precision is not a controller gain parameter to be tuned on the field; it is an invariant geometric and kinetic property of the planned path.

### 1.3 The Objective Hierarchy: Spread First, Then Time, Then Pose Error

In competitive robotics (such as FIRST LEGO League), high-speed failure is almost always systemic and unrecoverable. Project O.V.E.R.B.O.A.R.D formalizes this operational reality into a strict, non-negotiable objective hierarchy (`docs/PROJECT_GOAL.md` lines 59–69):

```
       ┌────────────────────────────────────────────────────────┐
       │   1. LEAST SPREAD (Bounded Reachability Tube)          │
       ├────────────────────────────────────────────────────────┤
       │   2. SHORTEST RUN TIME (Time-Optimal Along Frontier)   │
       ├────────────────────────────────────────────────────────┤
       │   3. SMALLEST RESIDUAL POSE ERROR (Collocation Bounds) │
       └────────────────────────────────────────────────────────┘
```

The rationale for this hierarchy is mathematically grounded:
- **Spread cannot be calibrated away**: Stochastic run-to-run dispersion caused by tire slip, lateral weight transfer, or carpet compliance results in unpredictable terminal poses.
- **Constant bias can be calibrated**: A trajectory that lands with high repeatability (zero spread) but a 5 mm constant offset can be trivial to compensate for via physical alignment or waypoint offsets.
- **Speed is subordinate to stability**: Minimizing duration at the expense of wheel-traction margin guarantees unrecoverable odometric corruption.

---

## 2. Direction Evaluation vs. Stated Goals (Requirement R1)

### 2.1 The Primary Goal: Reference Engineering & The 3 Classes of Failure

The primary goal of Project O.V.E.R.B.O.A.R.D is to generate time-optimal, precision-first trajectories for a differential-drive robot followed by a Ramsete tracking controller, such that run-to-run dispersion is minimized under real-world physical uncertainties.

`docs/PROJECT_GOAL.md` articulates the foundational failure taxonomy of dead-reckoned differential drive:

| Failure Class | Physical Mechanism | Manifestation | Resolution Domain |
|---|---|---|---|
| **Class 1: Recoverable Disturbance** | External lateral bump, floor seam, minor wheel slip. | Robot deviates from path; Ramsete steering commands correct pose back toward reference. | **Online Control Loop** (limited by controller gains, available wheel torque, and traction coefficient). |
| **Class 2: Control Failure** | Reference asks for unachievable acceleration, turn rate, or wheel velocity exceeding motor torque-speed limits. | Robot physically cannot execute commanded motion; actuators saturate; trajectory tracking fails completely. | **Offline Reference Geometry** (unfollowable path geometry; loop cannot resolve). |
| **Class 3: Measurement Failure** | Excessive feedback torque or violent deceleration breaks tire-mat traction; odometry slips; gyro saturates. | Odometry estimate silently corrupts; controller confidently steers toward a phantom pose; robot misses target. | **Offline Reference Dynamics** (sensing destroyed by aggressive reference commands). |

#### The Destructive Coupling Principle
The critical insight discovered in the project's foundational research is the direct, vicious coupling between Class 1 corrections and Class 3 measurement destruction:

$$\text{Class 1 Error} \implies \text{High Ramsete Gain Torque} \implies \text{Tire Traction Break} \implies \text{Class 3 Measurement Failure}$$

When an offline trajectory does not respect actuator dynamics or wheel jerk, the robot falls behind the reference (Class 1). The tracking controller reacts by demanding maximum restorative wheel force. Because the robot is already operating near its physical traction boundary, this restorative demand exceeds the normal load friction envelope:

$$F_{\text{wheel}} > \mu N_i \implies \text{Dynamic Wheel Slip}$$

Once wheel slip occurs, the dead-reckoned odometry belief $p_{\text{belief}}$ diverges permanently from ground truth $p_{\text{true}}$. The controller continues to drive the robot to where it *believes* the mission model is, causing catastrophic misses.

**Architectural Mitigation in Codebase:**
1. **Actuator Torque-Speed Boundary**: Implemented in `overboard/models/drivetrain_physics.py`, modeling the linear DC motor back-EMF limit:
   $$T(\omega) = T_{\text{stall}} \left(1 - \frac{|\omega|}{\omega_{\text{no-load}}}\right)$$
2. **Wheel Acceleration Ceilings**: Enforced directly in NLP constraints: $-a_{\text{limit}} \Delta t \le \Delta v \le a_{\text{limit}} \Delta t$.
3. **Continuous Wheel Jerk Minimization**: The optimizer penalizes $\Delta t_{\text{ref}}^2 \sum J_w^2$ across segments (KI-022, KI-024), guaranteeing $C^2$-continuous reference velocity without step torque spikes.
4. **Dynamic Lateral Weight Transfer**: The model dynamically evaluates normal loads across turns:
   $$N_L = \frac{1}{2}mg - \frac{m h_{\text{CG}} a_c}{W}, \quad N_R = \frac{1}{2}mg + \frac{m h_{\text{CG}} a_c}{W}$$
   preventing inside tire slip during aggressive late-apex sweeps.

#### 2.1.1 Environmental Contact Taxonomy: The Three Physical Contact Classes

In classical mobile robotics path planning, physical interaction with the environment is treated as a binary failure: an obstacle is either cleared or collided with. On competitive dead-reckoned robotics fields (e.g., FIRST LEGO League), however, physical contact is fundamentally non-homogeneous. Robots deliberately drive into perimeter walls to re-zero their odometry, and deliberately exert multi-axis wrenches against mission models to actuate mechanisms.

Project O.V.E.R.B.O.A.R.D formalizes physical interaction into **Three Distinct Physical Contact Classes**, deeply linking each to the project's foundational Failure Taxonomy and reachability tube dynamics:

```
                                ENVIRONMENTAL CONTACT TAXONOMY
      ┌───────────────────────────────────────┬───────────────────────────────────────┐
      │                                       │                                       │
      ▼                                       ▼                                       ▼
  TYPE A: DATUM CONTACT                   TYPE B: WORK CONTACT               TYPE C: UNCONTROLLED CRASH
  (Controlled Wall Squaring)              (Mission Mechanism Actuation)      (Dynamic Chassis Collision)
      │                                       │                                       │
      ├─ Bilateral geometric constraint       ├─ Multi-axis resistive wrench W_ext    ├─ Impulsive collision (F >> mu*m*g)
      ├─ Tube Contraction (Entropy Drop)     ├─ Tube Skew & Expansion (dL, dR, N_z) ├─ Catastrophic Tube Blowup
      ├─ Bounded bumper compliance [+-eps]    ├─ Motor torque / traction headroom     ├─ Structural failure (diverged: true)
      ▼                                       ▼                                       ▼
  Constructive Class 1 Nullification     High-Risk Catalyst for Class 2/3        Instantaneous Class 3 Destruction
  (Resets cumulative odometry drift)      (Must be pre-compensated in NLP)       (Permanently unexportable/rejected)
```

| Contact Class | Physical Mechanism | Dynamic & Kinematic Modeling | Reachability Tube Effect | Failure Taxonomy Relationship | Solver & Validator Formulation |
|---|---|---|---|---|---|
| **Type A: Datum Contact** | Gentle backing into perimeter wall, sliding against rail, or docking in V-guide. | Bilateral planar constraint: $\mathbf{v} \cdot \hat{\mathbf{n}}_{\text{wall}} = 0$, $\omega = 0$. Inelastic contact impact ($v_{\text{impact}} \le 0.08\,\text{m/s}$, $\Vert \theta - \theta_{\text{wall}} \Vert \le 8^\circ$). | **Tube Contraction (Information Gain)**: Spatial uncertainty interval collapses from centimeters down to mechanical bumper compliance $\epsilon_{\text{mech}} \approx \pm 0.5\text{--}1.0\,\text{mm}$. | **Constructive Class 1 Nullification**: Actively resets accumulated open-loop integration drift, preventing downstream escalation into Class 3 traction failure. | Enforces $v_{\text{impact}}$ and heading cone in CasADi NLP; applies non-expansive Hybrid Projection Operator $\mathcal{P}_{\text{wall}}$ in Immrax; resets hub dead-reckoning state on stall detection. |
| **Type B: Work Contact** | Actuating field mechanisms (pushing sliding crate, flipping latch lever, depressing spring bar). | Multi-axis resistive wrench: longitudinal force $F_{\text{ext}}(s)$, contact moment arm $d_{\text{arm}} \in [-W/2, +W/2]$ yielding yaw torque $\tau_{\text{ext}} = d_{\text{arm}} F_{\text{ext}}$, and vertical load transfer $\Delta N_z$. | **Tube Skew & Expansion**: Load uncertainty $[\underline{F}_{\text{ext}}, \overline{F}_{\text{ext}}]$ and asymmetric yaw torque skew the reachable tube laterally and expand the exit heading spread. | **High-Risk Catalyst for Class 2 & 3 Failures**: If unmodelled, external load causes motor torque starvation (Class 2) or high feedback torque that breaks tire traction ($F_w > \mu N_i$, Class 3). | IPOPT pre-compensates by decelerating before contact and allocating differential feedforward wheel thrust; Immrax validates traction margin $\mu N_i(\Delta N_z)$ and propagates heading spread. |
| **Type C: Uncontrolled Crash** | High-speed impact against mission model corner, edge clipping, or uncontrolled chassis spin into wall. | High-velocity impulse ($F_{\text{impact}} \gg \mu mg$), wheel bounce, structural deflection, gear tooth skipping, or gyroscope saturation ($\lvert \dot{\theta} \rvert > 2000^\circ/\text{s}$). | **Catastrophic Tube Blowup**: Interval bounds expand to infinity ($r_{\text{tube}} \to \infty$, `diverged: true`). Post-impact state is completely unobservable. | **Instantaneous Class 3 Measurement Failure**: Odometry belief permanently detaches from physical truth. Controller steers confidently toward phantom coordinates. | Treated as hard structural failure (`util > 1` on unclamped mission clearance). Unscored, strictly ineligible for export or hub execution, even under `--accept-score`. |

#### 2.1.2 Decoupled 1D Controllers vs. 2D Reference Tracking: Why Standard FLL Scripts Drift

To understand the practical necessity of Project O.V.E.R.B.O.A.R.D's reference engineering, one must contrast it against the default control architecture used by virtually all competitive FIRST LEGO League teams today: standard Pybricks MicroPython `DriveBase` scripts (such as `Snowbotics-2026-2027/rightmaprun.py`).

In typical FLL codebases, missions are composed of sequential, stop-and-spin primitive commands:
```python
drivebase.settings(straight_acceleration=500, turn_acceleration=500)
drivebase.straight(575)
drivebase.turn(-90)
drivebase.straight(450)
drivebase.turn(-45)
drivebase.straight(-150)
drivebase.settings(straight_speed=75)
drivebase.straight(-100)  # gentle mission push
```
Under the hood, Pybricks executes this motion using **two independent, decoupled 1D PID controllers**:
1. **Distance Controller**: Regulates linear travel $s = \frac{s_L + s_R}{2}$ against target $s_{\text{ref}}$ via symmetric wheel duty cycle.
2. **Heading Controller**: Regulates heading $\theta$ against target $\theta_{\text{ref}}$ via differential wheel duty cycle.

##### The Fundamental Control-Theoretic Flaw: Zero Cross-Track Feedback ($\frac{\partial \omega}{\partial e_y} = 0$)
In a path-following frame (Frenet-Serret coordinates along the nominal trajectory), the kinematic tracking error dynamics are governed by:
$$\dot{e}_s = v \cos(e_\theta) - v_{\text{ref}} + \omega_{\text{ref}} e_y$$
$$\dot{e}_y = v \sin(e_\theta) - \omega_{\text{ref}} e_s$$
$$\dot{e}_\theta = \omega - \omega_{\text{ref}}$$
where $e_s$ is along-track error, $e_y$ is lateral cross-track error, and $e_\theta = \theta - \theta_{\text{ref}}$ is orientation error.

In Pybricks' decoupled architecture:
$$\omega_{\text{cmd}} = \omega_{\text{ref}} + u_{\text{PID}}(e_\theta) = \omega_{\text{ref}} + K_{p,\theta} e_\theta + K_{d,\theta} \dot{e}_\theta + K_{i,\theta} \int e_\theta dt$$
**Crucially, there is zero mathematical dependence on lateral cross-track error:**
$$\frac{\partial \omega_{\text{cmd}}}{\partial e_y} \equiv 0$$
When an external disturbance (a carpet seam, mat ripple, loose caster wheel deflection, or transient wheel slip) displaces the robot laterally off line ($e_y \ne 0$), the heading controller successfully restores orientation parallel to the target line ($e_\theta \to 0$), and the distance controller drives until linear odometry reaches the target travel ($e_s \to 0$). However, because $\dot{e}_y = v \sin(e_\theta) \approx 0$ when $e_\theta = 0$, **the lateral error $e_y$ is completely unobservable and unrecoverable**:
$$e_y(t) = e_y(0) + \int_0^t v(\tau) \sin(e_\theta(\tau)) \, d\tau \ne 0$$
The robot tracks an offset phantom line parallel to its target path. As the run progresses, these uncorrected lateral displacements compound across turns, causing the robot to arrive centimeters away from the target mission model.

##### Contrast: OVERBOARD's 2D Ramsete Tracking Controller
In contrast, OVERBOARD plans time-optimal $C^2$-continuous 2D trajectories and tracks them with a non-linear Ramsete controller:
$$v = v_{\text{ref}} \cos(e_\theta) + k_v e_s$$
$$\omega = \omega_{\text{ref}} + k_\omega e_\theta + b \cdot v_{\text{ref}} \cdot \frac{\sin(e_\theta)}{e_\theta} \cdot e_y$$
where $k_\omega = 2 \zeta \sqrt{\omega_{\text{ref}}^2 + b v_{\text{ref}}^2}$. The non-linear cross-term $b v_{\text{ref}} \frac{\sin(e_\theta)}{e_\theta} e_y$ directly commands a corrective angular velocity proportional to lateral displacement $e_y$, steering the robot back onto the reference line and contracting the reachability tube.

##### Stop-and-Spin Acceleration Spikes vs. Continuous-Curvature Flow
Furthermore, standard scripts like `rightmaprun.py` force the robot to come to a complete mechanical stop at every waypoint, rotate in place, and accelerate from rest. This stop-and-spin structure has two destructive consequences:
1. **Time Inefficiency**: Up to 35%–50% of total run time is squandered in repeated deceleration and acceleration ramps.
2. **Class 3 Measurement Risk**: Rapid in-place turns demand high angular acceleration ($\alpha = \dot{\omega}$), inducing sharp wheel-force spikes:
   $$F_{\text{wheel}} = \frac{I_z \alpha}{W} \approx \frac{I_z \dot{\omega}}{W}$$
   On dusty competition mats, this peak torque exceeds the static friction boundary $\mu N_i$, breaking tire grip and silently destroying odometric belief.

This mathematical divide establishes the core motivation for **Proposed KI-069** (Pybricks Script Importer & Dual-1D Controller Reachability Audit) and **Proposed KI-070** (Legacy Script-to-Trajectory Converter & Optimizer): allowing teams to import existing scripts, visually and mathematically diagnose their decoupled 1D controller slip risks, and transform them into time-optimal, slip-bounded 2D trajectories.

---

### 2.2 The Secondary Goal: "Uncalibrated-to-Deployed" Vision vs. Codebase Reality

The secondary goal (`docs/PROJECT_GOAL.md` §Secondary goal) is **operational ease**: allowing an uncalibrated robot to transition from bare assembly to a deployed, validated, time-optimal trajectory unaided by internal solver expertise or hand-tuned code. The design specifies three single-command touchpoints:

```
[1. CALIBRATE] ──> python -m overboard.sysid.profile --out profile.json
                   python -m overboard.sysid.collect --conn ble
                   python -m overboard.sysid.fit session.csv --sheet form.csv
                         │
                         ▼
[2. GENERATE]  ──> python -m overboard.main -w mission.json --preset safe -o mission.traj
                         │
                         ▼
[3. EXECUTE]   ──> python -m overboard.deploy.hub_deploy --trajectory mission.traj --conn ble
```

#### Codebase Reality & The Current Implementation Gap
While the software machinery, mathematical transformations, and CLI/web pipelines are fully implemented, a critical reality gap remains:

1. **The 27-Measurement Tape Burden & The Zero-Tape Solution**:
   In `docs/CALIBRATION_PROCEDURE.md` (lines 159–161), full empirical calibration of odometry scales, heading scales, and brake slip historically required:
   > *"Nine poses per repeat, three repeats, 27 measurements, and the robot's mass three times on the scale."*
   If an operator relies solely on hub odometry without physical tape measurements, `overboard/sysid/collect.py` (lines 21–24) explicitly warns that heading scale and brake slip receive no ground truth and revert to uncalibrated defaults. This manual tape measurement requirement has been the steepest operational barrier preventing competition teams from adopting reference engineering.
   
   **The Empirical Resolution Path (Bridging to Phase 1.1 & Phase 2.2)**:
   While the full 27-measurement protocol is essential for research-grade statistical rigor (establishing 95% Student's $t$-confidence intervals under KI-010), research on digital twin parameter sensitivities (Q19, Q25 Component 1 in `docs/research/RQ-C_digital_twin_model.md`) demonstrates that odometric drift is overwhelmingly dominated by the three-parameter UMBmark triad: left/right wheel radius scales $(k_L, k_R)$ and effective track width ($b_{\text{eff}}$), accounting for $-231.4\,\text{mm}$ (~99.5%) of trajectory error reduction. Actuator motor parameters ($T_{\text{stall}}, \omega_{\text{no-load}}, \tau$, delay, backlash) require zero tape measurements as they are identified directly from internal motor encoder step logs.
   
   The roadmap directly resolves this burden through a two-fold engineering breakthrough:
   - **Phase 1.1 Subset Sensitivity Ablation & Quick Calibrate Mode**: Once Phase 1.1 (KI-020) captures physical hardware datasets over BLE, a systematic subset ablation will evaluate parameter recovery across reduced measurement batteries. Validating that a reduced 4- to 6-measurement protocol (e.g., one straight run and a bidirectional CW/CCW UMBmark square against a physical field border jig) captures $\ge 95\%$ of parameter accuracy enables a turnkey **"Quick Calibrate" mode** in the Studio UI, collapsing calibration time from 45 minutes to $< 3$ minutes.
   - **"Corner-Box" Zero-Tape Wall-Contact SysId Protocol**: Operating within an ordinary $0.6\,\text{m} \times 0.6\,\text{m}$ table corner (or launch zone), the robot self-zeros against orthogonal boundary walls via gentle stall contact ($y_0 = L_{\text{rear}} \pm 0.3\,\text{mm}, \theta_0 = 90.0^\circ \pm 0.1^\circ$), executes compact excursions (e.g., 250 mm CW/CCW UMBmark squares), and automatically reads out terminal heading error $\Delta\theta = \arcsin(\Delta s_{\text{contact}} / W)$ (where $W$ is drivebase track width) and position errors $(\Delta x, \Delta y)$ via automated contact stall touchoff against the walls—completely eliminating manual tape measures and human parallax error.
   - **Progressive "Anytime" Calibration Tiers**:
     - *Tier 1 (30 seconds, 0 tape, anywhere)*: In-place motor steps and gyro spins identify $T_{\text{stall}}, \omega_{\text{no-load}}$, and gyro scale, immediately unlocking fast unvalidated trajectory generation.
     - *Tier 2 (90 seconds, 0 tape, table corner)*: Corner-box contact homing identifies full differential wheel radii $(r_L, r_R)$, effective track width $b_{\text{eff}}$, wheel asymmetry $\delta_k$, drift slope, and brake slip, unlocking full `--validate` and `--preset safe` with $\ge 95\%$ of the parameter accuracy of the manual 27-measurement battery.
     - *Tier 3 (Gold Standard Full Battery)*: Optional laboratory benchmark across a 2 m runway for research verification.
2. **The Legacy Code Migration Chasm & Greenfield Adoption Barrier (Bridging to Proposed KI-069 & Proposed KI-070)**:
   In addition to calibration friction, competition teams face a severe software inertia barrier: the "greenfield dilemma." Teams routinely invest months developing complex, multi-stage Pybricks MicroPython scripts—such as `Snowbotics-2026-2027/rightmaprun.py`—featuring intricate transit chains, precise speed-split deceleration pushes (`straight(-150)` $\to$ `settings(straight_speed=75)` $\to$ `straight(-100)` $\to$ `straight(120)`), and commented mission alignments (`#Alignment: the right corner of the robot...`).
   
   Requiring teams to throw away their existing codebase and manually re-author waypoints from scratch in a new graphical interface is an insurmountable operational hurdle for coaches and students. Moreover, teams currently lack any objective, quantitative method to measure the fragility of their existing Pybricks code against tire slip or lateral drift.
   
   The roadmap directly bridges this chasm through a two-phase evolutionary path:
   - **Proposed KI-069 (Pybricks DriveBase Script Importer & Reachability Audit / Phase 2)**: Provides a non-destructive diagnostic on-ramp. An operator imports their existing `.py` script into Studio. The system parses the sequential command tape via an AST visitor, reconstructs the exact 1D trapezoidal/triangular velocity profiles at 50 Hz ($dt = 20\,\text{ms}$), and runs an Immrax interval reachability audit under closed-loop `pybricks_1d` propagation. Visualizing their familiar script on the field canvas alongside an expanding reachability tube ($\pm 5\text{--}12\,\text{cm}$ lateral spread due to zero cross-track error feedback) provides teams with immediate, mathematical proof of why their current decoupled 1D PID controller drifts under lateral slip, motivating adoption without forcing immediate code abandonment.
   - **Proposed KI-070 (Legacy Script-to-Trajectory Semantic Converter & Optimizer / Phase 4 Stretch)**: Provides the automated upgrade path: it semantically segments transit chains (high-speed straight/turn sequences) and collapses them into smooth, continuous $C^2$ CasADi/IPOPT splines while strictly pinning action strokes (low-speed mission pushes, stall alignments, and mechanism interactions), generating both native OVERBOARD `.traj` files for 2D Ramsete execution and refactored, traction-safe Pybricks `.py` scripts.
3. **Absence of Real Hardware Telemetry (KI-020 Open)**:
   As documented in `KNOWN_ISSUES.md` (KI-020 lines 98–99):
   > *"There is no real tracking log in the repository yet; the logger and fitter have only been exercised with synthetic data."*
   All validation metrics, reachability tubes, and parameter sensitivities in the documentation are currently derived from synthetic noise injections and the WSL2 rigid-body simulator oracle (`fll-sim`), not physical SPIKE Prime hardware runs.
4. **The Uncalibrated Validation Gate Seam**:
   When an uncalibrated robot is evaluated under `--validate`, open-loop reachability tubes often fail the default 20 mm envelope gate (KI-054). By default, the CLI writes nothing (`ClickException: Validator rejected the trajectory`). While safe, novice users find an unvalidated path refusing to export baffling unless they understand how to leverage `--preset safe`, `--envelope-limit-per-metre`, or `--accept-score`.

---

### 2.3 Architectural Evolution: What Succeeded vs. Empirical Pruning

The repository's strategy ledger (`docs/STRATEGY_LEDGER.md`) represents an exemplary record of empirical engineering. Hypotheses were implemented, benchmarked against rigorous criteria, and deleted when falsified.

```
+───────────────────────────────────────────────────────────────────────────────────────────+
|                                  STRATEGY EVOLUTION LEDGER                                |
+──────────────────────────┬───────────────────────┬────────────────────────────────────────+
| Strategy / Hypothesis    | Empirical Verdict     | Outcome & Architectural Action         |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Multi-Verse Pipeline &   | Falsified             | Permanently deleted and archived in    |
| JAX Refiner (KI-004)     | (0/30 rescues;        | git tag archive/legacy-2026-10.        |
|                          | slower than baseline) |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| 44-Gene Memetic Genetic  | Falsified             | Replaced by deterministic Kinetic      |
| Algorithm (GA)           | (Gen 0 seed won;      | Frontier analytical seeds (<1.2 ms).   |
|                          | stochastic waste)     |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Post-Solve Gradient      | Falsified             | Opt-in dead lever; recommended for     |
| Polish (--polish, Q16)   | (0/33 flips; 2-7x     | formal deprecation/retirement.         |
|                          | wall clock bloat)     |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Candidate Set Expansion  | Falsified             | Tail candidates inert by default       |
| (Q17: 6 candidates)      | (0 flips on 32 runs;  | (--candidates 2 default; 3 triad).     |
|                          | 126 µm plan collapse) | Anchor penalty ($w_{anchor}$) deleted. |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Trapezoidal Collocation  | Falsified             | Excised completely; 4-node Gauss-      |
| Mesh                     | (O(dt^3) truncation   | Legendre ($O(dt^7)$) made unconditional|
|                          | errors on curves)     | (KI-026, KI-051, KI-052).              |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| 3-Pillar Unified         | Succeeded             | Sole planning engine in the codebase;  |
| Trajectory Engine        | (Deterministic, fast, | deprecated flags hard-rejected.        |
|                          | physics-grounded)     |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Tracking Gate Nature     | Succeeded             | Proved 5 mm gate is real closed-loop   |
| (Q18 / RQ-A)             | (Discretization error | control residual, not a mesh artifact. |
|                          | <= 7.1 µm)            |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
| Digital Twin UMBmark     | Succeeded             | Lands belief-first (-231.4 mm error    |
| Calibration (Q25)        | (Simulated oracle     | reduction); belief feedback default.   |
|                          | agreement)            |                                        |
+──────────────────────────┼───────────────────────┼────────────────────────────────────────+
```

#### Detailed Case Studies of Pruned Directions

1. **The Multi-Verse Pipeline (KI-004)**:
   - *Original Concept*: Random sampling via Reeds-Shepp paths, scoring via a heuristic "critic", and local smoothing via JAX gradient descent.
   - *Why It Failed*: JAX gradient updates moved user-pinned waypoints, optimized a cost function disconnected from IPOPT's KKT conditions, and discarded refined segment time allocations. Across 30 benchmarks, it rescued 0 missions while producing plans 34% slower than trivial baselines.
   - *Resolution*: Deleted entirely from the repository.
2. **The 44-Gene Memetic GA**:
   - *Original Concept*: Evolving macro-parameters (`dt_mults`, `apex_offsets`, `theta_biases`) over 12 generations with IPOPT local polish.
   - *Why It Failed*: Telemetry revealed that the winning path was invariably discovered at **Generation 0** by the analytical seed bank. Subsequent generations expended 25 seconds of CPU time generating zero statistically significant improvements.
   - *Resolution*: Codified the underlying physics (kinetic hypotenuse, asymmetric entry, tangent momentum preservation) into `overboard/core/frontier_seed.py`, producing superior seeds in $< 1.2\,\text{ms}$.
3. **Gradient Polish Null Result (Q16)**:
   - *Original Concept*: Differentiating the Immrax reachability rollout with JAX autodiff to calculate $\nabla_{w} (\text{envelope})$ and re-solve IPOPT with sample weight biases.
   - *Why It Failed*: Evaluated on 33 candidate trajectories, it produced **zero verdict flips** and yielded byte-identical trajectories, while adding $2\times\text{--}7\times$ computational overhead.
4. **Seed Expansion Null Result (Q17)**:
   - *Original Concept*: Adding mirrored bow, Bezier spline, and reverse-seeded candidates (`--candidates 6`) to access alternative homotopy basins.
   - *Why It Failed*: Despite initial seed separation of $3.03\,\text{cm}$, IPOPT's objective pulled every candidate back into the identical local optimum (mean pairwise trajectory deviation: $126\,\mu\text{m}$). Adding an artificial anchor penalty ($w_{\text{anchor}} \|p - p_{\text{seed}}\|^2$) degraded flight duration by 33% to 142% without improving gate pass rates.

---

### 2.4 Safety, Verification & Honesty Contracts

Project O.V.E.R.B.O.A.R.D rejects the industry-standard paradigm of "silent failure" or optimistic approximation. It enforces four inviolable safety contracts:

```
[Solver: CasADi/IPOPT]
         │ (NLP convergence & waypoint boundary checks)
         ▼
[Validator: Immrax / Reachability]
         │ (Envelope, force, slip, and tracking gates)
         ├── FAILED (Structural) ──> HARD ABORT (Writes nothing to disk)
         ├── FAILED (Accuracy) ────> Writes .traj ONLY with --best-effort
         │                           (Sets hub_approved: false)
         ├── ACCEPTED (Score >= N) ─> Sets hub_approved: true (Explicit human override)
         └── PASSED (All Gates) ───> Sets hub_approved: true
                                     + Generates trajectory_sha256
                                     + Enforces score_version: 1
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
       [CLI: main.py --push-hub]             [Studio: POST /api/push]
                 │                                       │
                 ▼                                       ▼
      check_trajectory_approval()             check_trajectory_approval()
      (Recomputes SHA256, verifies           (Blocks job creation with HTTP 400
       approval & score version)              if unapproved or tampered)
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     ▼
                          [hub_deploy.py Subprocess]
                                     │
                          check_trajectory_approval()
                          (Secondary defense-in-depth gate)
                                     │
                                     ▼
                          Physical BLE / USB Push
```

1. **The Decision Score Contract (`score_version: 1`)**:
   - Implemented in `overboard/main.py` (lines 1805–1917) and `overboard/verification/validator.py`.
   - Scores candidates deterministically from 0 to 100 across four weighted categories: Physical ($r_{\text{phys}}$), Accuracy ($r_{\text{acc}}$), Quality ($r_{\text{qual}}$), and Duration ($r_{\text{dur}}$).
   - Profiles define weights: `precision` (20/35/35/10), `balanced` (25/25/25/25 default), `speed` (20/20/20/40).
   - **Strict Category Capping Invariant**: The overall score is **strictly capped at the score of any category the candidate failed**. If physical limits (force, slip, or collision) fail, the candidate score cannot exceed the physical score, preventing high speed from masking unsafe physics.
2. **Cryptographic Trajectory Binding**:
   - Implemented in `overboard/deploy/hub_deploy.py` (lines 194–202):
     ```python
     def trajectory_sha256(config, samples):
         payload = {"config": config, "samples": samples}
         blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
         return hashlib.sha256(blob.encode("utf-8")).hexdigest()
     ```
   - Before any Bluetooth or USB connection is initialized, `check_trajectory_approval()` parses the trajectory JSON, confirms `hub_approved == True` and `score_version == 1`, and recomputes the SHA-256 digest of `config` and `samples`. Any post-generation tampering immediately aborts execution.
3. **The Multi-Tier Validation Pipeline**:
   - **Tier 1 (CPU Audit)**: Fast, non-JAX kinematic and physical verification (`overboard/verification/validator.py`), auditing normal loads, motor curves, and sample bounds.
   - **Tier 2 (JAX Reachability Rollout)**: Closed-loop propagation under declared parameter uncertainties (`overboard/verification/immrax_validator.py`), verifying tracking error ($\le 5\,\text{mm}$ gate) and tube envelope ($\le 20\,\text{mm}$ or field clearance).
4. **Studio UI Honesty Guarantees**:
   - Pinned by `tests/test_studio_honesty.py`.
   - The browser interface cannot enable hardware push buttons for unvalidated or unapproved trajectories.
   - Solver failures automatically purge obsolete path ribbons from the 2D canvas, preventing operators from deploying residual paths.
   - CSS `[hidden]` rules cannot be bypassed by flexbox or inline display directives.

---

## 3. Codebase State & Operational Health

### 3.1 Core Solver & Verification Pipeline Health

The core computational pipeline represents an exceptionally solid implementation of non-linear programming and reachability analysis.

#### CasADi & IPOPT Execution Dynamics
- **Process Memory Limits**: Under Windows, the MUMPS linear solver previously suffered hard process crashes when memory usage spiked under parallel candidate solves. `overboard/core/optimizer.py` (line 21) explicitly sets `MUMPS_MEMORY_PERCENT = 25`, preventing out-of-memory aborts (KI-057).
- **Thread Safety Locks**: CasADi/IPOPT shared C++ runtime bindings are non-reentrant across OS threads on Windows. `overboard/core/optimizer.py` (line 14) guards all solver instantiations with a global re-entrant lock: `CASADI_IPOPT_LOCK = threading.RLock()`.
- **Gauss-Legendre Quadrature**: Trapezoidal collocation has been entirely eliminated. Interval velocity profiles are integrated using 4-node Gauss-Legendre quadrature (`_GAUSS_LEGENDRE_4`), achieving $\mathcal{O}(\Delta t^7)$ integration accuracy:
  $$\tau_i = \left(\frac{1}{2} - \frac{\sqrt{5 + 2\sqrt{10/7}}}{6\sqrt{5}}, \dots\right)$$
  This guarantees that trajectory position samples lie strictly on the physical curve traced by the velocity profile $(v, \omega)$, resolving KI-026, KI-051, and KI-052.
- **Waypoint Splitting**: Trajectory splitting (`split_at_boundaries=True`) occurs exclusively where the robot stops **and** the heading is pinned. At unstopped intermediate waypoints, continuity of wheel acceleration and force is strictly maintained across segments (KI-024).

#### Reachability Verification Models
The reachability engine (`overboard/verification/immrax_validator.py`) supports two distinct propagation modes:
1. `plant` (Default): Open-loop propagation of the continuous-time dynamics. Highly efficient, but the reachability tube grows monotonically over time and distance ($r = +0.97$ correlation with duration). Long trajectories ($> 2\,\text{m}$) often fail the absolute 20 mm gate purely due to elapsed duration (KI-054).
2. `tick`: Closed-loop propagation embedding the discrete 20 ms Ramsete controller inside the reachability step via mixed-Jacobian (`mjac`) inclusions. The controller's feedback action contracts the reachability tube, accurately modeling hardware error suppression. However, it incurs a $2\times\text{--}10\times$ computational overhead.

#### Field-Aware Clearance Gating
To address KI-054 without weakening physical safety, `--field-clearance <season>` was introduced. Instead of comparing the reachability tube against a flat 20 mm circle, the gate evaluates the robot's **heading-aware body box** against actual field obstacles:
- Accuracy clearance is clamped between $0.005\,\text{m}$ and $0.05\,\text{m}$ based on local obstacle margins.
- Physical clearance against mission models is tracked as its own failure class:
  $$\text{Clearance Ratio} = \frac{r_{\text{tube}}}{\max(\text{raw\_clearance}, 10^{-6})}$$
  A ratio $> 1.0$ indicates potential collision and triggers a physical failure that cannot be exported via `--best-effort`.

---

### 3.2 System Identification, Hardware Deployment & Studio UI

#### Architecture & Usability Parity
The user-facing ecosystem consists of two parallel interfaces sharing a common core:

```
                    ┌─────────────────────────────────────────┐
                    │               SHARED CORE               │
                    │  overboard.core  |  overboard.sysid     │
                    │  overboard.models|  overboard.deploy    │
                    └─────────────────────────────────────────┘
                                  ▲             ▲
                   ┌──────────────┘             └──────────────┐
                   │                                           │
┌──────────────────────────────────────┐     ┌──────────────────────────────────┐
│             CLI INTERFACE            │     │        BROWSER STUDIO UI         │
│  overboard/main.py                   │     │  overboard/viz/studio.html       │
│  overboard/sysid/profile.py          │     │  overboard/viz/studio.js         │
│  overboard/sysid/collect.py          │     │  overboard/gui_server.py         │
│  overboard/sysid/fit.py              │     │  overboard/viz/sysid.html        │
└──────────────────────────────────────┘     └──────────────────────────────────┘
```

#### Usability Strengths & Identified Friction Points
1. **Visual Waypoint Authoring**: Studio provides an interactive HTML5 2D canvas with direct waypoint dragging, heading handle manipulation, and real-time curvature feedback. In contrast, CLI requires editing raw JSON waypoint coordinate arrays in radians.
2. **Solve Feedback & Progress Streaming (KI-060)**:
   - *Current State*: During long solves (15–40 seconds when running candidate sets under JAX tick propagation), both CLI and Studio appear frozen. Studio renders a generic rotating spinner with no iteration counter, stage indicator, or estimated completion time.
3. **SysId Page Disconnection (KI-059)**:
   - *Current State*: The calibration workflow lives in a separate page (`/sysid`) from mission trajectory authoring (`studio.html`). Furthermore, launching a collection job acquires `_HUB_SCAN_LOCK` in `gui_server.py`, locking the server queue and preventing concurrent mission editing.
4. **Field Obstacle Authoring (KI-061)**:
   - *Current State*: Studio displays predefined season mission models. Operators cannot interactively draw custom keep-out polygons, dynamic clearance zones, or attachment clearance boxes on the canvas.
5. **Installation & Standalone Distribution Friction (KI-062)**:
   - *Current State*: While PyInstaller configuration (`overboard.spec`) and an Inno Setup script (`installer.iss`) exist for tag-driven releases, there is no turnkey, automated one-click download-and-run package for non-technical users. Installation currently requires manual git cloning, Python 3.12 virtual environment creation (`install.bat` / `sh install.sh`), and separate CLI/Studio invocation. Non-technical FLL coaches and students encounter environment configuration barriers, and standalone binaries lack code-signing trust, desktop tray management, and automatic update delivery.
6. **Legacy Codebase & Pybricks DriveBase Script Interface Gap (Proposed KI-069 & KI-070)**:
   - *Current State*: Currently, OVERBOARD operates as a pure greenfield tool: trajectories must be authored from scratch via Studio waypoints or mission JSON. Teams cannot import or audit their existing Pybricks MicroPython scripts (e.g. `Snowbotics-2026-2027/rightmaprun.py`). There is no AST parsing pipeline to visualize their commands on the field canvas, no 1D motion profile emulator to synthesize their exact motor timelines, and no reachability mode to evaluate the slip risk of Pybricks' decoupled 1D PID controllers against OVERBOARD's 2D Ramsete tracker.

---

### 3.3 Testing Infrastructure, Caching & CI Ecosystem

#### Test Registry Integrity
The test suite implements an exemplary integrity guard (`tests/test_suite_registry.py`). The test `TestEveryTestClassRuns` dynamically discovers all `unittest.TestCase` classes under `tests/` and asserts that every single class is explicitly registered in `run_tests.py:test_classes()`. This eliminates the common CI hazard of orphaned test modules silently decaying.

Currently, **958 active tests** execute across the suite, covering unit, regression, kinematics, physics, and UI inventory requirements with zero failures.

#### Test Cache Performance & Critical Finding
The project utilizes an AST-based test cache (`testcache.py`, `.test_cache.json`). The cache calculates SHA-256 fingerprints over AST imports, opened files, directories listed, subprocess calls, and installed environment package versions.
- **Cold run**: ~292 seconds (full JAX/Immrax rollouts).
- **Warm run**: ~5 seconds (skipping unchanged passing tests).

##### ⚠️ Critical Cache Invalidation Defect
In `testcache.py` (lines 52–55), the ignored directory set is defined as:
```python
_IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache",
    ".mypy_cache", "mats", "random_suite", "benchmarks", "output", ".roo",
}
```
`_IGNORED_DIRS` **does not include `.agents` or `.opencode`**. Whenever an agentic workflow writes plans, status updates, or handoffs into `.agents/teamwork/`, tests that inspect repository directory trees (e.g., `test_paths.py`, `test_fields.py`) detect hundreds of modified files. In recent runs, **801 file changes** were flagged, forcing **771 tests to re-run unnecessarily** and completely breaking warm cache acceleration.

#### Packaging & CI Matrix Limitations
- **PyInstaller Packaging**: Configured via `overboard.spec` as a **one-folder** distribution (`dist/OVERBOARD/`). One-file distribution was deliberately avoided because uncompressing tens of thousands of dynamic C-extensions on each launch incurred unacceptably high startup latency.
- **CI Matrix Validation Gap**: In `.github/workflows/desktop.yml` (line 72), JAX reachability validation (`--validate`) is executed **exclusively on Linux runners**:
  ```yaml
  if: runner.os == 'Linux'
  ```
  Consequently, Windows and macOS automated CI builds do not execute Immrax reachability tests, leaving potential platform-specific binary DLL or JAX XLA compilation issues undetected until manual testing.

---

## 4. Prioritized Next Steps Roadmap (Requirement R2)

### 4.1 Roadmap Summary Matrix

The roadmap is structured into four sequential phases, strictly ordered by the project's foundational hierarchy: **grounding and safety first, core solver capabilities second, analytics third, and stretch frontiers fourth**.

```
+────────────────────────────────────────────────────────────────────────────────────────────────────+
|                                    PROJECT ROADMAP MATRIX                                          |
+───────┬────────────────────────────────────────────────────────┬──────────┬────────────┬───────────+
| Phase | Focus Area / Milestone                                 | Priority | KI / RQ    | Timeframe |
+───────┼────────────────────────────────────────────────────────┼──────────┼────────────┼───────────+
|   1   | Physical Hardware Calibration & Digital Twin Grounding | P0       | KI-020/Q25 | Immediate |
|   1   | Formal Retirement of Ineffective Levers (--polish)     | P0       | Q16/Debt   | Immediate |
|   1   | Solver Progress Streaming & ETA Indicators             | P0       | KI-060     | Immediate |
|   1   | Test Cache Directory Ignore Patch                      | P0       | Debt       | Immediate |
+───────┼────────────────────────────────────────────────────────┼──────────┼────────────┼───────────+
|   2   | Native Obstacle Avoidance in CasADi NLP Formulation    | P1       | KI-061     | Med-Term  |
|   2   | Interactive Studio SysId Wizard & Zero-Tape Calibration| P1       | KI-059     | Med-Term  |
|   2   | Closed-Loop Telemetry & In-Situ Mission Profiling (DOB)| P1       | KI-064     | Med-Term  |
|   2   | Wall Datum Alignment & Hybrid Reset Maps (Type A)      | P1       | KI-054/New | Med-Term  |
|   2   | Pybricks Script Importer & 1D Reachability Audit       | P1       | Prop. KI-069| Med-Term  |
+───────┼────────────────────────────────────────────────────────┼──────────┼────────────┼───────────+
|   3   | Multi-Run Trajectory History & Regression Analytics    | P2       | KI-066     | Long-Term |
|   3   | Dynamic Battery Voltage Sag & Motor Derating Models    | P2       | KI-065     | Long-Term |
|   3   | Standalone App Packaging & One-Button Distribution     | P2       | KI-062     | Long-Term |
|   3   | Cross-Platform CI JAX Reachability Verification        | P2       | CI Debt    | Long-Term |
+───────┼────────────────────────────────────────────────────────┼──────────┼────────────┼───────────+
|   4   | Work Contact & Interaction Zones: Wrench & Load (Type B)| P3      | KI-063     | Stretch   |
|   4   | Left/Right Drivebase Asymmetry Detector from Logs      | P3       | KI-067     | Stretch   |
|   4   | Mission Attachment Profiles & Dynamic Geometry Swap    | P3       | KI-068     | Stretch   |
|   4   | Adaptive Discretization Mesh & Curvature Collocation   | P3       | Arch Init  | Stretch   |
|   4   | WebGL 3D Kinematic/Dynamic Simulator in Studio         | P3       | Plan       | Stretch   |
|   4   | Real-Time On-Hub Dynamic Re-planning Feasibility Study | P3       | Research   | Stretch   |
|   4   | Legacy Script-to-Trajectory Semantic Converter/Opt     | P3       | Prop. KI-070| Stretch   |
+───────┴────────────────────────────────────────────────────────┴──────────┴────────────┴───────────+
```

---

### 4.2 Phase 1: Immediate Grounding & Technical Debt Retirement (P0 / Near-Term)

#### 1.1 Physical Hardware Calibration & Telemetry Grounding (KI-020 / Q9 / Q25)
- **Description**: Execute the turnkey physical SysId rehearsal on a physical LEGO Technic SPIKE Prime hub over Bluetooth Low Energy. Capture ground-truth session CSV logs across the 9-test calibration battery, commit reference hardware datasets into `examples/sysid/`, and validate `overboard/sysid/fit.py` against real-world physical odometry and tape measurements.
- **Rationale**: KI-020 is the single open functional issue in the project. The central scientific thesis ("spread first, then time, then pose error") remains unproven on hardware as long as validation relies entirely on simulated noise and rigid-body oracles.
- **Concrete Action Items**:
  1. Connect a physical SPIKE Prime hub via BLE using `overboard.deploy.hub_ble`.
  2. Execute `python -m overboard.sysid.collect --conn ble --profile examples/drivebase_profile.example.json`.
  3. Conduct 3 repeats of the 9 calibration tests; record tape measurements in `calibration_sheet.csv`.
  4. Run `overboard/sysid/fit.py` to fit track width ($W$), wheel radii ($r_L, r_R$), motor stall torque ($T_{\text{stall}}$), and free-running speed ($\omega_{\text{no-load}}$).
  5. Commit `hardware_spike_prime_session.csv` and resulting `hardware_robot_config.json` to `examples/`.
  6. Verify that `main.py --sysid-fit hardware_robot_config.json --validate` successfully passes with realistic physical intervals.
- **Target Deliverables / Files**:
  - `examples/sysid/hardware_spike_prime_session.csv`
  - `examples/hardware_spike_prime.json`
  - Updates to `KNOWN_ISSUES.md` (transition KI-020 from Open to Closed).
  - Updates to `docs/CALIBRATION_PROCEDURE.md`.
- **Dependencies**: Physical LEGO SPIKE Prime hardware, BLE-enabled host computer.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Physical carpet pile and tire compliance introduce non-linearities not captured in the 1st-order step model.
  - *Mitigation*: Q25 Component 1 (UMBmark $k_L, k_R, b_{\text{eff}}$) accounts for effective track width geometry; residual variance will be captured in 95% Student's $t$-intervals.

#### 1.2 Formal Retirement of Ineffective Optimization Levers (`--polish` per Q16)
- **Description**: Formally deprecate and remove the `--polish` CLI flag and underlying post-solve gradient reachability logic.
- **Rationale**: Research Question Q16 evaluated gradient polish across 33 candidate trajectories and demonstrated a **strict null result**: zero verdict flips, byte-identical trajectory plans, and $2\times\text{--}7\times$ solve time inflation. Leaving dead levers in production confuses users and adds maintenance debt.
- **Concrete Action Items**:
  1. Remove `--polish` from `overboard/main.py` CLI click options.
  2. Add `--polish` to `tests/test_cli_ux.py:TestDeprecatedCliFlags` to pin rejection.
  3. Clean up uncalled gradient rollout helper routines in `overboard/core/optimizer.py`.
  4. Update `AGENTS.md` and `docs/AGENT_OPS.md` to reflect retirement.
- **Target Deliverables / Files**:
  - `overboard/main.py`
  - `overboard/core/optimizer.py`
  - `tests/test_cli_ux.py`
  - `AGENTS.md`
- **Dependencies**: None.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Breaking existing user scripts that pass `--polish`.
  - *Mitigation*: Provide clear Click deprecation error pointing to the Q16 null result documentation.

#### 1.3 Solver & Verification Pipeline Progress Streaming (KI-060)
- **Description**: Introduce real-time, multi-stage progress reporting during trajectory generation and verification across both CLI stdout and Studio UI (via Server-Sent Events / SSE).
- **Rationale**: Trajectory generation under `--validate` with closed-loop tick propagation (`--propagation tick`, the default in `--preset safe`) takes 15–40 seconds. Crucially, empirical profiling reveals that **IPOPT optimization accounts for only 10%–20% of this wall-clock window (2–5 seconds)**, while **JAX XLA JIT compilation and the Immrax mixed-Jacobian (`mjac`) interval reachability rollout account for 80%–90% (15–30 seconds)**. Merely attaching an iteration callback to IPOPT causes the progress indicator to rapidly advance to ~90% in 4 seconds and then appear completely frozen for 25 seconds during reachability analysis. The progress streaming architecture must explicitly reflect the true multi-stage execution pipeline.
- **Concrete Action Items**:
  1. Define a standardized, stage-aware progress protocol emitted across CLI stdout and exposed at `GET /api/jobs/{id}/progress`:
     ```json
     {
       "job_id": "job42",
       "stage": "reachability_immrax",
       "stage_index": 4,
       "stage_total": 5,
       "overall_percent": 68.5,
       "candidate_index": 1,
       "candidate_total": 3,
       "substage": "interval_rollout",
       "detail": "Propagating reachability tube: Tick 184/450",
       "elapsed_s": 14.2,
       "eta_s": 6.8
     }
     ```
  2. Implement an explicit 5-stage pipeline progress architecture:
     - **Stage 1: Analytical Seeding (`stage: "seeding"`, ~1% weight)**: Generation of kinetic frontier seeds (`sprint`, `sweeper`, `exploratory`) in `overboard/core/frontier_seed.py` (< 1.2 ms).
     - **Stage 2: IPOPT NLP Optimization (`stage: "solve"`, ~25% weight)**: Attach `opti.callback()` in `overboard/core/optimizer.py`, emitting iteration counter, objective function value, and primal/dual infeasibility (`iter`, `cost`, `inf_pr`, `inf_du`) throttled to every 5 iterations or $\ge 100\,\text{ms}$.
     - **Stage 3: Tier-1 Fast CPU Audit (`stage: "audit_cpu"`, ~4% weight)**: Kinematic limits, motor torque back-EMF, normal loads, and dynamic wheel slip checks via `validator.py:validate_samples` (10–50 ms).
     - **Stage 4: Tier-2 Immrax Verification (`stage: "reachability_immrax"`, ~68% weight)**:
       - Sub-phase 4a (`compiling_xla`): JAX XLA tracing and JIT compilation of `_tick_rollout_body()` under `JAX_COMPILE_LOCK` (displaying: `"Compiling closed-loop tick graph..."`).
       - Sub-phase 4b (`interval_rollout`): Mixed-Jacobian (`mjac`) discrete interval rollout via `lax.scan`, emitting tick progress per candidate (displaying: `"Propagating reachability tube: Tick t/T"`).
       - Sub-phase 4c (`clearance_audit`): Heading-aware body box clearance checks against field models and mat boundary.
     - **Stage 5: Decision Scoring & Hardware Safety Gate (`stage: "scoring"`, ~2% weight)**: Category scoring ($r_{\text{phys}}, r_{\text{acc}}, r_{\text{qual}}, r_{\text{dur}}$), eligibility check against `--accept-score`, cryptographic SHA-256 digest computation, and `.traj` disk export.
  3. Expose progress streaming in `overboard/gui_server.py` via Server-Sent Events (SSE) at `GET /api/jobs/{id}/progress` using `text/event-stream`.
  4. Update Studio UI (`studio.js`, `studio.html`) to render a multi-segment progress bar with active phase pill, candidate indicators (`Candidate 1/3: Immrax Rollout 45%`), and live wall-clock ETA calculated from running phase timers.
- **Target Deliverables / Files**:
  - `overboard/core/optimizer.py`
  - `overboard/verification/immrax_validator.py`
  - `overboard/main.py`
  - `overboard/gui_server.py`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.js`
  - `tests/test_gui_server.py`
- **Dependencies**: None.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Python callback overhead inside C++ IPOPT solve loop or JAX execution slowing down overall generation.
  - *Mitigation*: Decimate IPOPT callbacks to every 5 iterations; update Immrax rollout progress at coarse tick chunks (e.g. every 25 ticks / 0.5 s of trajectory time) outside inner XLA kernels.

#### 1.4 Test Cache Directory Ignore Patch
- **Description**: Add `.agents` and `.opencode` to `_IGNORED_DIRS` in `testcache.py`.
- **Rationale**: Agentic teamwork workflows continuously write state files into `.agents/teamwork/`. Because `testcache.py` currently tracks these directories, 800+ files are detected as modified, invalidating the test cache and inflating warm test execution from 5 s to 290 s.
- **Concrete Action Items**:
  1. Update `testcache.py:_IGNORED_DIRS` to include `".agents"`, `".opencode"`.
  2. Verify cache behavior by running `python run_tests.py --cache-status` and asserting that agent files no longer trigger invalidation.
- **Target Deliverables / Files**:
  - `testcache.py`
  - `tests/test_testcache.py`
- **Dependencies**: None.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Accidental omission of directories containing actual testable source code.
  - *Mitigation*: Both `.agents` and `.opencode` are strictly metadata directories; project rules forbid source code in either location.

---

### 4.3 Phase 2: Core Solver & Planning Capabilities (P1 / Medium-Term)

#### 2.1 Native Obstacle Avoidance in CasADi NLP Formulation (KI-061)
- **Description**: Formulate mission-model keep-out polygons and table boundary obstacles directly as smooth, mathematically well-conditioned nonlinear constraints inside the CasADi/IPOPT optimization problem.
- **Rationale**: Currently, obstacle avoidance is evaluated purely post-hoc via `--field-clearance`. If an unconstrained optimal path intersects a mission model, the validator rejects it, requiring human operators to manually insert intermediate avoidance waypoints. Incorporating smooth obstacle constraints allows IPOPT to discover collision-free racing lines automatically.
  
  **Rejection of High-Exponent Superquadrics**:
  Preliminary proposals suggested modeling rectangular obstacles via superquadrics:
  $$\left(\frac{x - x_{\text{obs}}}{a}\right)^{2n} + \left(\frac{y - y_{\text{obs}}}{b}\right)^{2n} \ge 1.0$$
  Mathematical analysis reveals that for $n \ge 2$, superquadric polynomials suffer from fatal optimization pathologies in interior-point solvers:
  1. *Gradient Vanishing Near Boundary*: The gradient $\frac{\partial g}{\partial x} \propto 2n \bar{x}^{2n-1}$ vanishes rapidly inside and near the boundary ($0.5^7 \approx 0.0078$ for $n=4$). If an initial guess or intermediate step lands inside the obstacle, the restorative gradient pushing the trajectory outward is virtually zero, stalling solver progress.
  2. *Hessian Explosion Far from Obstacle*: The second derivative $\frac{\partial^2 g}{\partial x^2} \propto 2n(2n-1) \bar{x}^{2n-2}$ explodes exponentially with distance ($56 \times 2^6 = 3584$ at $\bar{x} = 2.0$; $> 40,000$ at $\bar{x} = 3.0$).
  3. *MUMPS Linear Solver Failure*: Combining gradient vanishing near obstacles with Hessian explosion far away causes the KKT condition number $\kappa(K)$ to exceed $10^{12}$. IPOPT's MUMPS linear solver triggers costly inertia correction and regularization perturbations ($\delta_w I$), causing line-search filter rejections and solver stalls (`Restoration_Failed` or `Maximum_Iterations_Exceeded`).
- **Concrete Action Items**:
  1. Implement mathematically sound, $C^2$-continuous obstacle formulations with unit-magnitude gradients and uniformly bounded second derivatives:
     - **Primary: Smooth Log-Sum-Exp (LSE) Box Signed Distance Function (SDF)**:
       For an axis-aligned keep-out box centered at $(x_{\text{obs}}, y_{\text{obs}})$ with half-extents $(a, b)$ and face distance functions $f_1 = x - (x_{\text{obs}} + a)$, $f_2 = (x_{\text{obs}} - a) - x$, $f_3 = y - (y_{\text{obs}} + b)$, $f_4 = (y_{\text{obs}} - b) - y$:
       $$\text{SDF}_{\text{LSE}}(x, y; \alpha) = \frac{1}{\alpha} \ln \left( \sum_{i=1}^4 \exp(\alpha f_i(x, y)) \right)$$
       where $\alpha \approx 25\text{--}40\,\text{m}^{-1}$ defines the corner-smoothing radius ($\approx 2.5\text{--}4\,\text{cm}$).
       Enforce the constraint at each collocation sample $k$:
       $$\text{SDF}_{\text{LSE}}(x_k, y_k; \alpha) \ge R_{\text{safe}}$$
       where $R_{\text{safe}} = R_{\text{robot}} + d_{\text{margin}}$.
       *Mathematical Guarantees*:
       - Gradient magnitude is strictly bounded: $\|\nabla \text{SDF}_{\text{LSE}}\| \le 1$ everywhere, approaching the unit outward normal along each face and never vanishing inside or near the obstacle.
       - The Hessian $\nabla^2 \text{SDF}_{\text{LSE}}$ is the scaled covariance of face unit normals, strictly positive semi-definite (convex) and uniformly bounded by $\|\nabla^2 \text{SDF}_{\text{LSE}}\| \le \alpha$ everywhere across the field.
     - **Secondary: Smooth Hyperboloid Corner-Rounding Norm**:
       Smooth the Euclidean distance to the clamped box interval using the Chen-Harker-Kanzow-Smale plus function $\psi_\epsilon(u) = (u + \sqrt{u^2 + \epsilon^2})/2$ and hyperboloid regularization:
       $$\Phi_\epsilon(x, y) = \sqrt{ \psi_\epsilon(|x - x_{\text{obs}}|_\epsilon - a)^2 + \psi_\epsilon(|y - y_{\text{obs}}|_\epsilon - b)^2 + \epsilon^2 } - \epsilon \ge R_{\text{safe}}$$
       maintaining unit-gradient asymptotes ($\|\nabla \Phi_\epsilon\| \to 1$) and $O(1/r)$ decaying Hessians.
  2. Incorporate obstacle signed distance constraints into `TrajectoryOptimizer._solve_once()` in `overboard/core/optimizer.py`, scaling constraints by $1/R_{\text{safe}}$.
  3. Add CLI flag `--avoid-obstacles` and support passing obstacle arrays via mission JSON schema:
     ```json
     "obstacles": [
       {"name": "mission_model_crane", "x": 0.85, "y": 0.45, "width": 0.20, "length": 0.15, "margin": 0.02}
     ]
     ```
  4. Ensure kinetic frontier seeds (`overboard/core/frontier_seed.py`) query obstacle geometries and seed waypoints routing outside obstacle convex hulls, preventing solver initialization inside non-convex basins.
  5. Expose interactive keep-out box drawing and sizing tools on the Studio 2D Canvas (`studio.js`), allowing operators to draw rectangular obstacle zones with live clearance visualization.
  6. **Intentional Contact Deconfliction Mask (`allow_contact_obstacles`)**:
     To resolve the direct mathematical conflict between obstacle avoidance keep-out bounds and intentional physical contact (such as Item 2.4 Type A wall-squaring or Item 2.3/4.1 Type B work interactions), implement per-segment and per-waypoint obstacle deconfliction masks:
     ```json
     "allow_contact_obstacles": ["table_border_south", "mission_model_crane"]
     ```
     When a waypoint declares `"contact_mode": "wall_align"` or an interaction zone declares external forces against a specific mission model, the optimizer auto-populates `allow_contact_obstacles`, disabling the repulsive $\text{SDF}_{\text{LSE}} \ge R_{\text{safe}}$ constraint strictly for the active target surface along that segment, preventing the NLP from fighting intentional docking or pushing maneuvers.
- **Target Deliverables / Files**:
  - `overboard/core/optimizer.py`
  - `overboard/core/frontier_seed.py`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.js`
  - `tests/test_optimizer.py`
- **Dependencies**: Phase 1 completion.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Multiple proximate obstacles creating narrow, highly non-convex channels that trap local gradient steps.
  - *Mitigation*: Combine LSE SDF with soft slack variables $\xi_k \ge 0$ penalized quadratically in the objective during initial iterations ($w_{\text{obs}} \sum \xi_k^2$), tightening to hard constraints during convergence.

#### 2.2 Interactive Studio SysId Wizard, Zero-Tape Calibration & Quick Calibrate Mode (KI-059)
- **Description**: Integrate the system identification and drivebase calibration pipeline directly into `studio.html` as a unified, interactive tab (`tab-calibrate`), eliminating the separate `/sysid` page and replacing the manual 27-measurement tape protocol with an automated **"Zero-Tape" Corner-Box Wall-Contact** procedure, empirical subset sensitivity ablation, turnkey **"Quick Calibrate" mode (4–6 measurements)** capturing $\ge 95\%$ parameter accuracy, and fault-tolerant atomic micro-trials.
- **Rationale**: `docs/CALIBRATION_PROCEDURE.md` requires 27 manual tape measurements across a 2-meter runway to fit wheel radii, wheelbase, and brake slip. Navigating between `studio.html` and `sysid.html` creates operational friction, while a single measurement error or accidental table bump corrupts an entire 21-test batch. In research settings (Q25 Component 1), identifying effective wheel radii and track width via UMBmark bidirectional square paths ($(k_L, k_R, b_{\text{eff}})$) resolved $-231.4\,\text{mm}$ of tracking error (~99.5% reduction), while actuator dynamics ($T_{\text{stall}}, \omega_{\text{no-load}}, \tau$, delay, backlash) are identified directly from internal motor encoder logs with zero tape measurements. Embedding zero-tape contact homing and progressive anytime calibration directly into Studio makes digital-twin calibration accessible in under 90 seconds on a standard competition table.
- **Concrete Architecture & Action Items**:
  1. **Phase 1.1 Subset Sensitivity Ablation**:
     - Using the full physical 27-measurement ground-truth dataset collected on SPIKE Prime hardware in Phase 1.1 (KI-020), execute a systematic subset ablation benchmarking parameter recovery of reduced measurement sets against the full 27-measurement baseline:
       - Baseline: Full 27 measurements (3 repeats of straight, turn, multi-stop, brake-300, brake-600) with 95% Student's $t$-intervals.
       - Candidate A (12 measurements): 3 straight + 3 turn CW + 6 brake runs.
       - Candidate B (6 measurements): 1 straight + 1 CW square + 1 CCW square (2 repeats each).
       - Candidate C (Quick Calibrate, 4 measurements): 1 straight run + 1 CW square + 1 CCW square (using physical field border corner jig).
     - Verify that Candidate C recovers $\ge 95\%$ of parameter accuracy for $(k_L, k_R, b_{\text{eff}})$ and validates safely against the digital twin.
  2. **Part 1.1 "Corner-Box" Wall-Contact Calibration (Zero Tape, 0.6 m x 0.6 m Space)**:
     - Implement the 3-step closed-loop corner homing and ground-truth readout protocol:
       - **Step 1: Datum Homing (Self-Zeroing)**: The robot backs gently into the South wall at $v \approx -0.04\,\text{m/s}$ until motor duty cycle reaches stall threshold ($|u| \ge 40\%$), wheel velocity drops to $|\omega_i| < 0.05\,\text{rad/s}$ for $\ge 150\,\text{ms}$, and gyro yaw rate flattens ($|\dot{\theta}| < 0.05^\circ/\text{s}$). The chassis passively squares against the flat wall, mechanically pinning the starting pose:
         $$y_0 = L_{\text{rear}} \pm 0.3\,\text{mm}, \quad \theta_0 = 90.0^\circ \pm 0.1^\circ$$
         Reset internal odometry belief and zero gyro integration. (Optionally touch West wall to pin $x_0 = L_{\text{side}} \pm 0.3\,\text{mm}$).
       - **Step 2: Compact Excursion in a 60 cm x 60 cm Box**: The robot executes compact open-loop test trajectories within the table corner:
         - 250 mm CW and CCW UMBmark squares at $v \le 0.15\,\text{m/s}$ (avoiding tire slip).
         - In the presence of wheel asymmetry $\delta_k = \frac{r_R - r_L}{r_{\text{nom}}}$ and wheelbase error $\tau = \frac{b_{\text{nom}}}{b_{\text{eff}}} - 1$, straight legs curve into arcs of radius $R = \frac{b_{\text{nom}}}{\delta_k}$, and in-place turns sweep $\alpha = \frac{\pi}{2}(1 + \tau)$, landing the robot at uncorrected pose $\mathbf{p}_{\text{end}} = (x_0 + \Delta x, y_0 + \Delta y, \theta_0 + \Delta\theta)$.
       - **Step 3: Contact-Based Ground Truth Readout**: The robot returns to the South and West walls to read out ground-truth errors automatically without a tape measure:
         - *Heading Error Readout ($\Delta\theta$)*: Robot drives slowly backward into the South wall ($v \approx -0.03\,\text{m/s}$). The first rear bumper contact pad strikes at wheel travel $s_1$, inducing a pivot until the second pad strikes at $s_2$. The differential travel recorded by the left and right wheel encoders $\Delta s_{\text{contact}} = |s_R^{\text{contact}} - s_L^{\text{contact}}|$ over drivebase track width $W$ directly measures terminal heading misalignment (while rear bumper contact pad span $W_b$ defines the mechanical contact baseline):
           $$\Delta\theta = \arcsin\left(\frac{s_R^{\text{contact}} - s_L^{\text{contact}}}{W}\right) \approx \frac{\Delta s_{\text{contact}}}{W}$$
           (Note: while the bumper pad provides the mechanical pivot datum against the wall, the differential travel $\Delta(s_R - s_L) = W \cdot \Delta\theta$ is recorded by the wheel encoders separated by track width $W$). With track width $W \approx 140\text{--}160\,\text{mm}$ and 1° motor ticks ($0.48\,\text{mm}$ arc), angular resolution is $\sigma_{\Delta\theta} \approx 0.17^\circ\text{--}0.20^\circ$, matching or exceeding manual visual protractors.
         - *Longitudinal Error Readout ($\Delta y$)*: Total average wheel travel to wall stall $s_y = \frac{s_L + s_R}{2}$ compared against nominal return distance yields $\Delta y = s_y - s_{y,\text{nom}}$.
         - *Lateral Error Readout ($\Delta x$)*: Robot pulls forward 50 mm, turns $90^\circ$, and backs into West wall until stall, yielding $\Delta x = s_x - s_{x,\text{nom}}$.
       - Feed measured $(\Delta x_{\text{cw}}, \Delta y_{\text{cw}}, \Delta\theta_{\text{cw}})$ and $(\Delta x_{\text{ccw}}, \Delta y_{\text{ccw}}, \Delta\theta_{\text{ccw}})$ directly into `overboard/sysid/fit.py`'s existing `_umbmark_closed_form` and `_fit_lsq` solvers to identify $k_L, k_R, b_{\text{eff}}$.
  3. **Part 1.2 Atomic, Fault-Tolerant Micro-Trials in Studio**:
     - Replace monolithic 21-test batch with independent, idempotent 5-second micro-trials:
       - `[T1: Straight Step]` (5s): 100% duty cycle step forward/reverse (500 ms bursts); fits motor back-EMF, $k_v$, time constant $\tau$, and command delay.
       - `[T2: CW Spin]` (5s): In-place $360^\circ$ spin; fits gyro yaw scale factor and motor torque symmetry.
       - `[T3: CCW Spin]` (5s): Counter-clockwise spin; isolates gear backlash and friction asymmetry.
       - `[T4: Wall Square CW]` (10s): 250 mm CW square with corner-box wall-contact readout.
       - `[T5: Wall Square CCW]` (10s): 250 mm CCW square with corner-box wall-contact readout.
     - **Automatic Bad-Run Rejection**: Host audits telemetry before accepting each trial:
       - *Gyro Spike Detector*: Evaluates angular acceleration $\alpha_z(t) = \frac{\Delta \Omega_z}{\Delta t}$; flags external kicks, table jolts, or caster drops if $|\alpha_z| > 1200^\circ/\text{s}^2$.
       - *Early Stall Detector*: Flags premature obstacle obstruction if motor duty $u \ge 60\%$ while $\omega \le 0.05\,\text{rad/s}$ at distance $< 85\%$ of target.
       - *Statistical Outlier Filter*: Rejects trials whose residuals exceed $3\sigma$ from the pooled mean.
       - *UI Behavior*: Flagged trial card turns **amber** with diagnostic label (e.g. `[BUMP DETECTED]`), and a single-click **"Retry Trial"** button allows repeating only that 5-second trial without restarting the session.
  4. **Live "Good Enough" Stopping (Progressive Anytime Calibration Tiers)**:
     - *Tier 1: Instant Quick-Start (30s, Zero Tape, Anywhere)*: Runs T1 + T2 + T3 in place. Calibrates motor curve ($T_{\text{stall}}, \omega_{\text{no-load}}$) and gyro scale. Unlocks fast unvalidated trajectory generation.
     - *Tier 2: Production Precision / Corner-Box (90s, Zero Tape, Table Corner)*: Runs Tier 1 + T4 + T5 against corner walls. Calibrates full differential wheel radii $(r_L, r_R)$, effective track width $b_{\text{eff}}$, wheel asymmetry $\delta_k$, drift slope, and brake slip. Unlocks `--validate` and `--preset safe` with $\ge 95\%$ of full digital-twin precision.
     - *Tier 3: Gold Standard Full Battery (Optional / Lab Benchmark)*: Legacy 27-measurement tape battery across 2 m runway for research verification.
  5. **Studio Workflow Integration**:
     - Embed `tab-calibrate` into `studio.html` with real-time card indicators, animated corner-box homing diagram, and instant profile export to `STATE_ROOT/robots/`.
     - Release `_HUB_SCAN_LOCK` in `gui_server.py` when idle to allow simultaneous trajectory inspection.
- **Target Deliverables / Files**:
  - `overboard/sysid/fit.py` (enhanced with automated contact stall readout parsing)
  - `overboard/sysid/corner_box.py` (dedicated corner-box homing and micro-trial runner)
  - `overboard/viz/studio.html` (`tab-calibrate` DOM elements)
  - `overboard/viz/studio.js` (micro-trial state machine, amber retry handling, anytime tier selectors)
  - `overboard/gui_server.py` (micro-trial execution endpoints)
  - `docs/CALIBRATION_PROCEDURE.md`
  - `tests/test_corner_box_sysid.py`
  - `tests/test_studio_inventory.py`
- **Dependencies**: Phase 1 hardware data (KI-020).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Flexible or non-perpendicular custom LEGO rear bumper attachments introducing angular readout offsets.
  - *Mitigation*: Provide bumper calibration step in wizard verifying bumper rigidity; fall back to tire-edge contact or Tier 1 spinning if rear chassis is irregular.

#### 2.3 Closed-Loop Hub Telemetry Ingestion & In-Situ Mission Profiling (KI-064)
- **Description**: Enable automated capture, parsing, and overlay of robot execution logs directly after a mission run over BLE/USB, and introduce a real-time **In-Situ Disturbance Observer (DOB)** that dynamically estimates external interaction forces and contact torques from physical manipulator tasks, providing a one-click Studio workflow to bake empirical loads back into the trajectory planner.
- **Rationale**: Trajectory planning assumes free-space motion ($F_{\text{ext}} = 0, \tau_{\text{ext}} = 0$). In competition missions, interacting with field models (pushing latches, sliding heavy gates, or lifting levers) imposes unmodelled external loads ($1\text{--}8\,\text{N}$) and off-center torques. When uncompensated, these loads cause motor speed droop, excessive Ramsete feedback torque, and tire slip (Class 3 failure), permanently destroying dead-reckoned odometry. Expecting students to measure dynamic actuation loads with a mechanical spring scale (KI-063) is impractical. Transforming the robot into its own dynamic force sensor allows empirical loads to be profiled and compensated automatically.
- **Concrete Architecture & Action Items**:
  1. **Automated Telemetry Capture & Plan vs. Reality Canvas Overlay**:
     - Update `overboard/deploy/hub_deploy.py` to buffer and stream 50 Hz execution telemetry (`t_ms`, `v_L`, `v_R`, `duty_L`, `duty_R`, `yaw_rate_deg_s`, `pose_x`, `pose_y`, `heading`) into `last_run.csv` upon trajectory completion.
     - In `studio.js`, render the measured execution path in magenta alongside the nominal planned ribbon and Immrax reachability tube.
     - Display a "Plan vs. Reality" comparison card showing terminal tracking error, peak wheel speed error, and reachability tube enclosure.
  2. **In-Situ Disturbance Observer (DOB) Formulation**:
     - Compute nominal motor tractive forces using the calibrated Tier 1/2 electro-mechanical parameters:
       $$F_i(t) = \frac{T_i(t)}{r_i} = \frac{1}{r_i} \left[ T_{\text{stall}} \cdot u_i(t) - \frac{T_{\text{stall}}}{\omega_{\text{no-load}}} \cdot \omega_i(t) \right], \quad i \in \{L, R\}$$
     - Evaluate forward acceleration $\dot{v}_{\text{meas}}(t)$ and angular acceleration $\dot{\Omega}_{\text{meas}}(t)$ from encoder velocities and gyro yaw rate via zero-phase 2nd-order Butterworth low-pass filter ($f_{\text{cutoff}} = 10\,\text{Hz}$).
     - Harmonize coordinate convention: CCW-positive yaw $\Omega_z$, $+y$ left of centerline, $F_{\text{ext}} > 0$ opposing forward motion.
     - Reconstruct external disturbance force $\hat{F}_{\text{ext}}(t)$ along the chassis heading from linear momentum balance:
       $$\hat{F}_{\text{ext}}(t) = \left( F_L(t) + F_R(t) \right) - m \dot{v}_{\text{meas}}(t) - F_{\text{drag}}(v_{\text{meas}}(t))$$
     - Reconstruct external disturbance yaw torque $\hat{\tau}_{\text{ext}}(t)$ about the vertical axis from angular momentum balance ($I_z \dot{\Omega}_{\text{meas}} = \frac{W}{2}(F_R - F_L) - \tau_{\text{drag}} - \hat{\tau}_{\text{ext}}$):
       $$\hat{\tau}_{\text{ext}}(t) = \frac{W}{2}\left( F_R(t) - F_L(t) \right) - \tau_{\text{drag}}(\Omega_{\text{meas}}(t)) - I_z \dot{\Omega}_{\text{meas}}(t)$$
       where for a left-side contact ($d_{\text{arm}} > 0$), retarding the left side induces $\dot{\Omega}_{\text{meas}} < 0$, yielding $\hat{\tau}_{\text{ext}} > 0$ (a clockwise disturbance torque).
     - Compute the effective contact moment arm:
       $$\hat{d}_{\text{arm}}(t) = \frac{\hat{\tau}_{\text{ext}}(t)}{\max(|\hat{F}_{\text{ext}}(t)|, 0.5\,\text{N})}$$
     - Parameterize the estimated disturbance profile along trajectory arc length: $\hat{F}_{\text{ext}}(s), \hat{\tau}_{\text{ext}}(s)$.
  3. **Studio One-Click "Bake Mission Load into Waypoint/Segment" & Planar Pre-Compensation**:
     - *End-to-End Ownership*: Phase 2.3 owns core planar wrench equilibrium ($F_{\text{ext}}(s)$ and $\tau_{\text{ext}}(s) = d_{\text{arm}} F_{\text{ext}}(s)$), ensuring "Bake Mission Load" works end-to-end immediately without waiting for Phase 4 non-linear primitives.
     - When peak disturbance along a segment exceeds threshold ($|\hat{F}_{\text{ext}}| > 1.0\,\text{N}$), Studio displays an interactive interaction card:
       `[Detected Mission Interaction: F = 4.2 N ± 0.6 N, Torque = +0.18 N·m (Arm: +4.3 cm) from s = 0.52m to 0.78m]`
     - Operator clicks **"Bake Mission Load into Waypoint"**, which writes the empirical load envelope directly into the segment's `interaction_forces` field in the mission JSON:
       ```json
       "interaction_forces": [{
         "segment_index": 2, "s_start_m": 0.52, "s_end_m": 0.78,
         "force_n": 4.2, "force_uncertainty_n": 0.8, "moment_arm_m": 0.043
       }]
       ```
     - Studio immediately triggers a CasADi/IPOPT and Immrax re-solve:
       - *IPOPT Feedforward Pre-Compensation*: Solver pre-allocates motor torque headroom ($|F_i| \le F_{\text{motor,max}} - \frac{1}{2} F_{\text{ext}}$), reduces approach speed before contact to operate motors at peak torque efficiency, and allocates differential thrust $F_L > F_R$ so $\frac{W}{2}(F_R - F_L) < 0$ directly counteracts $\hat{\tau}_{\text{ext}} > 0$, eliminating yaw lag before disturbance twist can build.
       - *Immrax Traction Gate*: Verifies that dynamic weight transfer under load preserves normal tire friction margin ($\mu N_i > F_i$), guaranteeing zero tire slip.
- **Target Deliverables / Files**:
  - `overboard/sysid/disturbance_observer.py` (DOB algorithm and filter implementation)
  - `overboard/deploy/hub_deploy.py` (streaming log ingestion)
  - `overboard/gui_server.py` (telemetry parsing and DOB API endpoints)
  - `overboard/viz/studio.js` (telemetry ribbon plotting, DOB profile card, "Bake Load" action)
  - `overboard/core/optimizer.py` (interaction force constraint integration)
  - `overboard/verification/immrax_validator.py` (interaction force interval reachability)
  - `tests/test_disturbance_observer.py`
  - `tests/test_hub_deploy.py`
- **Dependencies**: Phase 1 hardware data (KI-020) and Phase 2 Item 2.2 (SysId wizard).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Telemetry packet loss over Bluetooth corrupting numerical derivatives during rapid accelerations.
  - *Mitigation*: Buffer telemetry in hub RAM and transmit complete binary log packet upon trajectory termination.

#### 2.4 Wall Datum Alignment & Hybrid Reset Maps for Reachability Tube Contraction (Type A Contact)
- **Description**: Introduce native support for Type A Datum Contacts (wall-squaring and border-rail alignment) across the mission specification schema, the CasADi/IPOPT trajectory optimizer, the Immrax reachability engine, and hub execution firmware. Treat planar wall contact not as an obstacle violation, but as an intentional hybrid event that contractively projects uncertain state intervals onto mechanical datum surfaces.
- **Rationale**: `KNOWN_ISSUES.md:112–115` (KI-054) identifies that open-loop reachability tubes grow monotonically with elapsed time and distance, causing the 20 mm envelope gate pass rate to collapse on paths longer than 2 metres (69% at 1–2 m, 25% at 2–4 m, 0% above 4 m). In competitive robotics, teams eliminate accumulated odometry drift by squaring against field walls. Without mathematical modelling of wall datum contacts, the solver cannot plan wall-squaring maneuvers without triggering obstacle penetration gates, and the reachability validator cannot reflect the massive entropy reduction that physical contact delivers.
- **Concrete Action Items**:
  1. **Mission Schema Extension**: Add waypoint attribute `"contact_mode": "wall_align"` (or `"wall_slide"`), declaring target boundary plane (e.g., $y = y_{\text{wall}}$), approach direction, approach velocity ceiling ($v_{\text{impact}} \le 0.08\,\text{m/s}$), orientation tolerance cone ($|\theta - \theta_{\text{wall}}| \le 8^\circ$), and holding duration ($\Delta t_{\text{hold}} \approx 0.25\,\text{s}$).
  2. **CasADi NLP Formulation (`overboard/core/optimizer.py`)**:
     - Constrain impact velocity at contact sample $k_c$: $|v(k_c)| \le v_{\text{impact, max}}$.
     - Constrain approach heading to parallel alignment cone: $\theta_{\text{wall}} - 8^\circ \le \theta(k_c) \le \theta_{\text{wall}} + 8^\circ$.
     - Enforce stationary holding phase for $\Delta t_{\text{hold}}$ with gentle continuous forward force ($0.5\text{--}1.5\,\text{N}$) respecting KI-024 wheel acceleration continuity across boundary transitions.
  3. **Hybrid Dynamics & Immrax Projection Operator (`overboard/verification/immrax_validator.py`)**:
     - Define hybrid state space $(\mathcal{C}, f, \mathcal{D}, g)$ where jump set $\mathcal{D}_{\text{wall}} = \{ \mathbf{x} \mid \phi_{\text{wall}}(\mathbf{x}) \le 0 \land \dot{\phi}_{\text{wall}}(\mathbf{x}) < 0 \}$.
     - Implement the non-expansive Hybrid Projection Operator $\mathcal{P}_{\text{wall}}: \mathbb{I}\mathbb{R}^n \to \mathbb{I}\mathbb{R}^n$:
       $$[y]^+ = [y_{\text{wall}} + L_{\text{rear}} - \epsilon_{\text{mech}}, \; y_{\text{wall}} + L_{\text{rear}} + \epsilon_{\text{mech}}]$$
       $$[\theta]^+ = [\theta_{\text{wall}} - \epsilon_{\theta}, \; \theta_{\text{wall}} + \epsilon_{\theta}]$$
       $$[v_y]^+ = [0, 0], \quad [\omega]^+ = [0, 0]$$
       where $\epsilon_{\text{mech}} \approx \pm 0.5\text{--}1.0\,\text{mm}$ (bumper compliance) and $\epsilon_{\theta} = \arctan(2\epsilon_{\text{mech}}/L_{\text{bumper}}) \approx \pm 0.3^\circ\text{--}0.5^\circ$.
     - Re-initialize downstream interval reachability propagation from the collapsed interval box, resetting cumulative position and heading spread to near-zero.
  4. **Hub Firmware Execution & Stall Detection (`pybricks_code/ramsete_compact.py`, `hub_mission.py`)**:
     - Implement dedicated wall-align execution primitive that detects mechanical stall via wheel velocity threshold ($|\omega| < 2.0^\circ/\text{s}$ for $> 50\,\text{ms}$ under duty cycle $\ge 25\%$) and gyro rate flattening ($|\dot{\theta}| < 1.0^\circ/\text{s}$).
     - On confirmed stall, atomically reset hub dead-reckoning state: $\hat{y} \leftarrow y_{\text{wall}} + L_{\text{rear}}$, $\hat{\theta} \leftarrow \theta_{\text{wall}}$.
- **Target Deliverables / Files**:
  - `overboard/core/optimizer.py`
  - `overboard/verification/immrax_validator.py`
  - `pybricks_code/ramsete_compact.py`
  - `pybricks_code/hub_mission.py`
  - `overboard/viz/studio.js` (visual indicator for wall-alignment waypoints)
  - `tests/test_wall_alignment.py`
- **Dependencies**: Native Obstacle Avoidance (Item 2.1 / KI-061) to define field obstacle and wall boundaries; Phase 1.1 (KI-020) hardware baseline.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: High-velocity impact damaging LEGO attachment geometry or rebounding before stall confirmation.
  - *Mitigation*: Hard constraint in CasADi optimizer capping approach velocity to $v_{\text{impact}} \le 0.08\,\text{m/s}$ with a required 0.25 s holding phase.

#### 2.5 Pybricks DriveBase Script Importer & Dual-1D Controller Reachability Audit (Proposed KI-069)
- **Description**: Implement a dedicated ingestion, emulation, and reachability auditing pipeline for standard Pybricks MicroPython `DriveBase` scripts (such as `Snowbotics-2026-2027/rightmaprun.py`). Enable operators to import their legacy `.py` scripts directly into the Studio UI, parse the sequential command tape, synthesize the exact decoupled 1D trapezoidal velocity profile at 50 Hz ($dt = 20\,\text{ms}$), and execute a closed-loop interval reachability audit (`--propagation pybricks_1d`) in Immrax that models Pybricks' decoupled distance and heading PID loops to visualize tube divergence, wheel slip risk, duration, and Decision Score alongside OVERBOARD's 2D Ramsete controller.
- **Rationale**: The overwhelming majority of FLL competition teams program their robots using Pybricks' built-in `DriveBase` class. Scripts like `rightmaprun.py` feature dozens of sequential `straight()`, `turn()`, and `settings()` calls with speed-split deceleration steps (`straight(-150)` $\to$ `settings(straight_speed=75)` $\to$ `straight(-100)` $\to$ `straight(120)`). However, teams currently have no objective, scientific method to audit why these scripts frequently miss mission models under competition conditions.
  
  As established in Section 2.1.2, Pybricks implements **two decoupled 1D PID controllers** (`distance_control` and `heading_control`) that completely lack cross-track error $e_y$ feedback ($\frac{\partial \omega}{\partial e_y} \equiv 0$). When a lateral disturbance, carpet seam, or wheel slip occurs, the heading loop keeps the robot pointed parallel to the target line, but the accumulated lateral offset is completely unobservable and uncorrectable. Providing an automated script importer and reachability audit delivers an immediate, zero-friction diagnostic tool: teams can see their exact code rendered on the field mat, witness the rapid interval explosion of their decoupled 1D controller ($\pm 5\text{--}15\,\text{cm}$ spread), and obtain an objective mathematical benchmark before adopting 2D reference trajectories.
- **Concrete Architecture & Action Items**:
  1. **AST & Sandboxed Mock-Device Recorder (`overboard/importers/pybricks_script.py`)**:
     - Implement a robust Python AST parser and sandboxed mock-device execution harness capable of recording Pybricks script command tapes without requiring physical hardware:
       - Extracts drivebase method calls: `drivebase.straight(distance)`, `drivebase.turn(angle)`, `drivebase.curve(radius, angle)`, `drivebase.arc(radius, angle)`, `drivebase.settings(straight_speed, straight_acceleration, turn_rate, turn_acceleration)`, `drivebase.use_gyro(True/False)`.
       - Handles procedural scripting constructs: loops, function calls, arithmetic expressions, and variable assignments.
       - Parses metadata comments for field alignment conventions: e.g., `#Alignment: the right corner of the robot, third thick line from the blue arc...`, automatically mapping text clues or providing an interactive start-pose pin $(x_0, y_0, \theta_0)$ on the Studio canvas.
       - Preserves sequential speed-split deceleration sequences (e.g., high-speed approach `straight(-150)` followed by low-speed push `settings(straight_speed=75)` $\to$ `straight(-100)`).
  2. **Pybricks v4.1.1 Motion Profile Synthesizer (`overboard/models/pybricks_drivebase.py`)**:
     - Emulate the exact motion profile generator of Pybricks firmware v4.1.1:
       - Discretizes each sequential movement into decoupled 1D trapezoidal or triangular velocity profiles sampled at $dt = 20\,\text{ms}$ ($50\,\text{Hz}$):
         - *Straight leg*: $\omega_k = 0$, $v_k$ ramps at $a_{\text{straight}}$ to $v_{\text{straight}}$, cruises, and decelerates at $-a_{\text{straight}}$ to a complete halt ($v=0$).
         - *In-place turn*: $v_k = 0$, $\omega_k$ ramps at $\alpha_{\text{turn}}$ to $\Omega_{\text{turn}}$, rotates, and decelerates to a complete halt ($\omega=0$).
         - *Curve/Arc leg*: Constant curvature $\kappa = 1/R$, simultaneous linear and angular trapezoidal scaling.
       - Inserts configurable settling pauses ($\Delta t_{\text{settle}} \approx 50\text{--}100\,\text{ms}$) between consecutive moves matching Pybricks' internal PID target-reached criteria.
       - Emits a fully populated OVERBOARD `samples` array: $[t_k, x_k, y_k, \theta_k, v_k, \omega_k, v_{L,k}, v_{R,k}, \dots]$ with boundary metadata identifying transit moves vs. action strokes.
  3. **Closed-Loop `pybricks_1d` Propagation in Immrax (`overboard/verification/immrax_validator.py`)**:
     - Add `--propagation pybricks_1d` mode to the interval reachability engine:
       - Formulates the closed-loop system dynamics under Pybricks' dual decoupled 1D PID controllers:
         $$u_{\text{linear}} = K_{p,s} (s_{\text{ref}} - s) + K_{d,s} (v_{\text{ref}} - v) + K_{i,s} \int (s_{\text{ref}} - s) \, dt$$
         $$u_{\text{steer}} = K_{p,\theta} (\theta_{\text{ref}} - \theta) + K_{d,\theta} (\omega_{\text{ref}} - \omega) + K_{i,\theta} \int (\theta_{\text{ref}} - \theta) \, dt$$
       - **Mathematical Propagation of Unobservable Lateral Interval**:
         In the path frame, $\dot{e}_y = v \sin(e_\theta) - \omega_{\text{ref}} e_s$. Because steering commands $u_{\text{steer}}$ depend solely on $e_\theta$, lateral error $e_y$ has zero eigenvalue feedback ($\lambda_y \equiv 0$).
         Under interval bounds $[e_\theta] \in [-\epsilon_\theta, +\epsilon_\theta]$ and lateral slip uncertainty $[\Delta v_y] \in [-\epsilon_y, +\epsilon_y]$, the interval width $\text{rad}([e_y](t))$ grows strictly monotonically:
         $$\text{rad}([e_y](t)) = \text{rad}([e_y](0)) + \int_0^t \left( |v(\tau)| \sin(\text{rad}([e_\theta](\tau))) + \epsilon_y \right) d\tau$$
         Demonstrates via mixed-Jacobian (`mjac`) inclusions why the reachability tube balloons to $\pm 8\text{--}18\,\text{cm}$ over a 2 m run.
       - Evaluates dynamic wheel slip margin $\mu N_i$ during aggressive in-place spin accelerations ($I_z \alpha / W$).
       - Generates a full Decision Score (`score_version: 1`) report for the imported script, calculating physical, accuracy, quality, and duration category ratings.
  4. **Studio UI Integration ("Import Pybricks .py" Panel)**:
     - Add an **"Import Pybricks (.py)"** button to the top file toolbar in `overboard/viz/studio.html`.
     - Update `docs/STUDIO_UI_INVENTORY.md` and `tests/test_studio_inventory.py` to pin button and modal DOM IDs, preserving strict inventory compliance.
     - Provide a modal file-drop dialog with start-pose configurator (field coordinates $x_0, y_0$ and heading handle $\theta_0$, with auto-fill from `#Alignment:` comments).
     - Render the imported script's path ribbon on the 2D canvas in cyan, with toggleable overlay comparing its diverging decoupled 1D reachability tube against an equivalent 2D Ramsete tube.
     - Display an **"Audit Summary Card"** showing: Total Run Time, Stop-and-Spin Time Waste (e.g. `14.2s (42% of run spent stopped/spinning)`), Peak Slip Risk, Terminal Tube Spread ($\pm 11.4\,\text{cm}$), and Decision Score.
- **Target Deliverables / Files**:
  - `overboard/importers/pybricks_script.py`
  - `overboard/models/pybricks_drivebase.py`
  - `overboard/verification/immrax_validator.py`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.js`
  - `docs/STUDIO_UI_INVENTORY.md`
  - `tests/test_pybricks_importer.py`
  - `tests/test_studio_inventory.py`
- **Dependencies**: Phase 1 completion; existing Immrax reachability engine.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Complex Python control flow (such as dynamic while-loops waiting for color sensor thresholds) that cannot be statically resolved by AST parsing.
  - *Mitigation*: Fall back to sandboxed mock-device execution recording calls until script exit; mark sensor-wait branches as action stroke boundaries on the canvas.

---

### 4.4 Phase 3: Robustness, Analytics & Post-Twin Enhancements (P2 / Long-Term)

#### 3.1 Multi-Run Trajectory History & Regression Analytics in Studio (KI-066)
- **Description**: Implement a persistent SQLite or JSON-backed execution history store tracking mission runs across sessions, displaying drift trends and repeatability statistics.
- **Rationale**: Competition teams run dozens of trials to assess consistency. Storing run history enables statistical evaluation of true spread on hardware, proving the project's core claim.
- **Concrete Action Items**:
  1. Create `overboard/sysid/history.py` managing a local database in `STATE_ROOT/history.db`.
  2. Record mission name, trajectory hash, robot config, ambient battery voltage, and measured stopping poses.
  3. Expose history endpoints in `gui_server.py` (`GET /api/history/{mission}`).
  4. Render an interactive "Repeatability Cloud" on the Studio canvas showing the empirical stopping dispersion versus the theoretical Immrax reachability tube.
- **Target Deliverables / Files**:
  - `overboard/sysid/history.py`
  - `overboard/gui_server.py`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.js`
  - `tests/test_history.py`
- **Dependencies**: Phase 2 telemetry ingestion.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Database corruption or unbounded file growth in desktop distribution.
  - *Mitigation*: Use lightweight, zero-dependency JSON records keyed by mission SHA-256 with auto-pruning.

#### 3.2 Dynamic Battery Voltage Sag & Motor Derating Models (KI-065)
- **Description**: Model the effect of battery voltage discharge on DC motor stall torque and no-load speed.
- **Rationale**: LEGO rechargeable lithium-ion battery packs drop from ~8.3 V fully charged to ~7.2 V under load. As voltage drops, available motor torque and speed decrease proportionally:
  $$\omega_{\text{no-load}}(V) \propto V, \quad T_{\text{stall}}(V) \propto V$$
  A trajectory planned at 8.2 V will suffer Class 2 control failures when executed at 7.3 V.
- **Concrete Action Items**:
  1. Add `battery_voltage_v` and `battery_nominal_v` fields to `RobotConfig`.
  2. Implement linear scaling of torque-speed curves in `overboard/models/drivetrain_physics.py`:
     $$T_{\text{stall}}(V) = T_{\text{stall,nom}} \left(\frac{V}{V_{\text{nom}}}\right)$$
  3. Update `overboard/sysid/fit.py` to record battery voltage reported by the hub during calibration.
  4. Add a battery level selector / warning banner in Studio UI.
- **Target Deliverables / Files**:
  - `overboard/models/drivetrain_physics.py`
  - `overboard/models/robot_model.py`
  - `overboard/sysid/fit.py`
  - `tests/test_drivetrain_physics.py`
- **Dependencies**: Phase 1 hardware data.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Internal battery impedance causes dynamic voltage sag during sudden acceleration spikes.
  - *Mitigation*: Introduce conservative voltage derating factor ($V_{\text{plan}} = V_{\text{meas}} - 0.4\,\text{V}$) during planning.

#### 3.3 Cross-Platform CI JAX Reachability Verification
- **Description**: Expand `.github/workflows/desktop.yml` to execute JAX reachability tests (`--validate`) across Windows, macOS, and Linux runners.
- **Rationale**: Currently, `--validate` is tested only on Linux CI runners. Windows and macOS desktop installers are released without automated verification of JAX XLA compilation or Immrax interval arithmetic, creating release vulnerability.
- **Concrete Action Items**:
  1. Optimize JAX test execution in CI by enabling cached compilation kernels (`OVERBOARD_JAX_CACHE`).
  2. Remove the `if: runner.os == 'Linux'` restriction for a targeted validation smoke test in `desktop.yml`.
  3. Add an automated smoke test running `python -m overboard.main -w examples/example_straight.json --validate --preset fast` on all three OS matrix jobs.
- **Target Deliverables / Files**:
  - `.github/workflows/desktop.yml`
- **Dependencies**: None.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Extended CI runner runtimes or Windows runner timeouts.
  - *Mitigation*: Execute a minimal single-segment validation case that compiles in $< 15\,\text{s}$.

#### 3.4 Standalone App Packaging & One-Button Release Distribution (KI-062)
- **Description**: Package Project O.V.E.R.B.O.A.R.D into self-contained, one-folder desktop bundles for Windows, macOS, and Linux using PyInstaller and Inno Setup, enabling double-click execution that launches the local server and opens the browser Studio UI without manual Python environment management.
- **Rationale**: `KNOWN_ISSUES.md:194–202` emphasizes that running the application currently requires cloning the repository, creating a virtualenv via `install.bat` / `sh install.sh`, installing dependencies, and executing `python -m overboard.main --gui`. This presents a steep barrier for non-programmer FLL coaches, students, and tournament teams. Foundational packaging scripts exist (`overboard.spec`, `installer.iss`, `overboard_desktop.py`, `.github/workflows/desktop.yml`), but end-to-end automated GitHub release distribution with offline documentation bundling and in-app update notifications remains open.
- **Concrete Action Items**:
  1. Maintain PyInstaller one-folder bundling specification in `overboard.spec` (packaging solver, studio assets, and JAX runtime; avoiding one-file startup extraction delays).
  2. Maintain `installer.iss` for building Windows executable setup wizards (`dist/OVERBOARD-setup-{#Version}.exe`) that install to `%LOCALAPPDATA%\OVERBOARD` without requiring administrative privileges.
  3. Ensure `overboard/paths.py` cleanly separates read-only bundle assets (`ASSET_ROOT`) from writable user state (`STATE_ROOT` / `OVERBOARD_HOME`), copying initial `pybricks_code/` templates on first launch.
  4. Bundle offline documentation (`docs/`, `overboard/viz/help.html`, root `.md`) served directly by `gui_server.py` at `/help.html`.
  5. Enhance `.github/workflows/desktop.yml` to trigger on `v*` tags, automate asset compression, and attach release binaries (`.exe`, `.zip`, `.tar.gz`) to GitHub releases.
  6. Verify desktop launcher `overboard_desktop.py` flags (`--run-cli`, `--run-hub`) when running in frozen environment (`sys.frozen`), launching Studio headless without an intrusive command prompt console window.
  7. Add an in-app update check in `overboard/gui_server.py` that queries GitHub Releases and alerts operators when a new version is available.
- **Target Deliverables / Files**:
  - `overboard.spec`
  - `installer.iss`
  - `overboard_desktop.py`
  - `overboard/paths.py`
  - `overboard/gui_server.py`
  - `.github/workflows/desktop.yml`
  - `overboard/viz/help.html`
- **Dependencies**: Cross-Platform CI JAX Reachability Verification (Item 3.3).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Platform security barriers (Windows SmartScreen "Unknown Publisher" and macOS Gatekeeper quarantine) blocking unsigned standalone binaries.
  - *Mitigation*: Provide automated code-signing hooks in CI, and document clear, one-line unquarantine instructions (`xattr -d com.apple.quarantine`) for macOS in `docs/DESKTOP_INSTALL.md`.

---

### 4.5 Phase 4: Exploratory & Stretch Frontiers (P3 / Stretch)

#### 4.1 Work Contact & Interaction Zones: Non-Linear Contact Primitives, 3D Load Transfer & DOB Calibration (KI-063 / Type B Contact)
- **Description**: Upgrade the drivetrain physics engine, CasADi NLP optimizer, and Immrax reachability validator to model advanced Type B Work Contact mechanics: non-linear force primitives (Gaussian latch breakaway pulses, compliant spring stops), 3D vertical pitch/roll load transfer ($\Delta N_{\text{drive}} = -\frac{F_{\text{ext}} h_{\text{contact}}}{L_{\text{wheelbase}}}$), and automated empirical latch profiling calibrated via the Phase 2.3 Disturbance Observer.
- **Rationale**: While Phase 2.3 (Item 2.3 / KI-064) provides end-to-end planar wrench pre-compensation ($F_{\text{ext}}(s), \tau_{\text{ext}}(s) = d_{\text{arm}} F_{\text{ext}}(s)$), complex competition mechanisms exhibit highly non-linear, non-planar behavior. Forces applied above the ground plane ($h_{\text{contact}} > 0$) induce vertical pitch load transfer ($\Delta N_z$) that dynamically unloads the drive axle and drastically depresses the tire traction ceiling ($\mu N_i$). Furthermore, spring-loaded latches and snap-fit mechanisms require non-linear spatial profiles (breakaway force spikes followed by low sliding friction) that cannot be captured by simple boxcar approximations. Extending the core planar framework to handle 3D pitch dynamics and non-linear primitives ensures robust execution against heavy or latched mission models.
- **Concrete Action Items**:
  1. **Non-Linear Interaction Zone Primitives**: Extend interaction zones along path segments $s \in [s_{\text{start}}, s_{\text{end}}]$ with specialized $C^2$-smooth profile primitives:
     - *Gaussian Breakaway Latch*: $F_{\text{ext}}(s) = F_{\text{base}} + (F_{\text{peak}} - F_{\text{base}}) \exp\left(-\frac{(s - s_{\text{trip}})^2}{2 \sigma_{\text{latch}}^2}\right)$, modeling spring latch trip pulses.
     - *Compliant Spring Stop*: $F_{\text{ext}}(s) = k_{\text{spring}} (s - s_{\text{contact}}) \cdot \sigma\left(\frac{s - s_{\text{contact}}}{\epsilon}\right)$, modeling elastic bumper stops.
     - *Boxcar Sliding Friction*: $C^2$-regularized spatial sigmoid ramps $\sigma\left(\frac{s - s_{\text{start}}}{\epsilon}\right) - \sigma\left(\frac{s - s_{\text{end}}}{\epsilon}\right)$.
  2. **3D Pitch/Roll Normal Load Transfer in `drivetrain_physics.py`**:
     Extend `diff_drive_wheel_forces` and `wheel_normal_forces` to incorporate vertical pitch and roll overturning moments under coordinate conventions (CCW $\Omega_z$, $+y$ left, $+x$ forward, $F_{\text{ext}} > 0$ opposing motion):
     $$F_L(s) = \frac{1}{2} m a - \frac{I_z \alpha}{W} + F_{\text{ext}}(s) \left( \frac{1}{2} + \frac{d_{\text{arm}}}{W} \right)$$
     $$F_R(s) = \frac{1}{2} m a + \frac{I_z \alpha}{W} + F_{\text{ext}}(s) \left( \frac{1}{2} - \frac{d_{\text{arm}}}{W} \right)$$
     where a left-side contact ($d_{\text{arm}} > 0$) retarding the left chassis induces a clockwise yaw disturbance that is counteracted by feedforward thrust $F_L > F_R$.
     $$N_{\text{drive}}(s) = mg \left(\frac{L_{\text{rear}}}{L_{\text{wheelbase}}}\right) - \frac{F_{\text{ext}}(s) h_{\text{contact}}}{L_{\text{wheelbase}}}$$
     $$N_{L/R}(s) = \frac{1}{2} N_{\text{drive}}(s) \mp \frac{m h_{\text{CG}} v \omega}{W} \mp \frac{d_{\text{arm}} F_{\text{ext}}(s) h_{\text{contact}}}{W L_{\text{wheelbase}}}$$
     $$F_{\text{traction, } i}(s) = \mu N_i(s)$$
  3. **IPOPT Solver Pre-Compensation for Non-Linear Loads (`overboard/core/optimizer.py`)**:
     - Pre-compensate non-linear breakaway spikes by slowing approach speed before $s_{\text{trip}}$ to ensure motors operate at maximum torque margin.
     - Allocate asymmetric differential motor thrust ($F_L > F_R$ for left contacts) to cancel external yaw torque without steering lag.
     - Dynamically bound wheel thrust against the reduced normal load friction limit: $|F_i(s)| \le \mu N_i(s)$.
  4. **Immrax Reachability & Interval Peak Force Propagation (`overboard/verification/immrax_validator.py`)**:
     - Propagate parameter uncertainty in breakaway force $[F_{\text{peak}}]$ and contact height $[h_{\text{contact}}]$.
     - Verify that the worst-case axle unloading $\Delta N_{\text{drive}}$ does not induce loss of traction or wheel lift-off ($N_i > 0$).
  5. **Empirical Latch Profiling via Phase 2.3 DOB (Automated Telemetry Calibration)**:
     - Replace obsolete manual spring-scale measurement protocols by leveraging the Phase 2.3 In-Situ Disturbance Observer.
     - When executing an unmodelled trial run against a latch or spring mechanism, the DOB logs the measured resistance curve $\hat{F}_{\text{ext}}(s)$. Studio automatically fits the Gaussian breakaway parameters ($F_{\text{peak}}, s_{\text{trip}}, \sigma_{\text{latch}}$) via non-linear least squares and bakes them directly into the mission schema.
- **Target Deliverables / Files**:
  - `overboard/models/drivetrain_physics.py`
  - `overboard/core/optimizer.py`
  - `overboard/verification/immrax_validator.py`
  - `overboard/viz/studio.js`
  - `tests/test_drivetrain_physics.py`
- **Dependencies**: Phase 2 Item 2.3 (DOB telemetry ingestion) and Phase 1 (KI-020 digital twin).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Sharp breakaway latch dynamics inducing numerical gradient discontinuities in IPOPT.
  - *Mitigation*: Enforce $C^2$ smoothness across all latch profile primitives using analytic Gaussian or polynomial transition kernels.

#### 4.2 Left/Right Drivebase Asymmetry Detector from Run Telemetry (KI-067 / Stretch)
- **Description**: Implement an automated diagnostic analyzer that isolates and quantifies systematic mechanical asymmetry between left and right drivetrains (such as wheel diameter tolerances, gearbox drag, or uneven motor wear) by processing repeated hub run logs.
- **Rationale**: `KNOWN_ISSUES.md:244–253` notes that a dragging wheel or weak motor manifests as persistent heading drift, but existing tools (`sysid_compare.py`) conflate this with generic tracking error. Detecting asymmetry requires systematic differential analysis across bidirectional runs (UMBmark formulation $E_d, E_b$).
- **Concrete Action Items**:
  1. Build asymmetry diagnostic module in `overboard/sysid/compare.py` / `overboard/sysid/asymmetry.py` implementing UMBmark bidirectional square-path and straight-line regression (Q25 Component 1).
  2. Ingest telemetry logs from repeated mission executions via KI-064 / `hub_deploy.py`.
  3. Compute effective wheel radius diameter error $E_d = (r_R - r_L) / r_{\text{nom}}$ and effective wheelbase ratio $E_b = b_{\text{actual}} / b_{\text{nominal}}$.
  4. Display an asymmetry diagnostic alert in Studio UI when $|E_d| > 0.5\%$, recommending independent left/right radius corrections in `RobotConfig` or mechanical inspection of axle bushings.
- **Target Deliverables / Files**:
  - `overboard/sysid/compare.py`
  - `overboard/sysid/fit.py`
  - `overboard/models/robot_model.py`
  - `overboard/viz/studio.js`
  - `tests/test_sysid_compare.py`
- **Dependencies**: KI-064 (closed-loop telemetry ingestion) and KI-020.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Confounding mat seam bumps or table tilt with robot mechanical asymmetry.
  - *Mitigation*: Require bidirectional calibration runs (clockwise and counterclockwise turn loops) to cancel external directional biases.

#### 4.3 Mission Attachment Profiles & Dynamic Geometry Swapping (KI-068 / Stretch)
- **Description**: Enable configuration and per-mission selection of modular attachment profiles declaring physical geometry deltas (front/back bumper overhangs, tool width) and inertial alterations (mass, center of mass offset, rotational inertia delta).
- **Rationale**: `KNOWN_ISSUES.md:254–263` notes that FLL robots frequently swap tools between mission runs, altering the chassis bounding box and inertial properties. Currently, `robot_model.py` assumes a static bounding rectangle (`front_bumper_m`, `back_bumper_m`, `width_m`), causing `--field-clearance` collision checks to evaluate against the bare chassis, masking severe physical collisions when wide or protruding attachments are mounted.
- **Concrete Action Items**:
  1. Extend `RobotConfig` schema in `overboard/models/robot_model.py` to accept named attachment definitions:
     `attachments: {"collector": {"front_bumper_m": 0.16, "back_bumper_m": 0.08, "width_m": 0.22, "mass_delta_kg": 0.15, "inertia_delta_kg_m2": 0.0004}}`.
  2. Add CLI flag `--attachment <name>` and Studio dropdown for selecting active attachment per mission.
  3. Update `TrajectoryOptimizer` to dynamically adjust vehicle dynamics and motor force limits using effective combined mass and inertia ($I_z = I_{z,\text{base}} + m_{\text{att}} d^2$).
  4. Update `immrax_validator.py` and `heading_box()` to construct the exact bounding polygon for the active attachment profile when evaluating `--field-clearance`.
  5. Dynamically render the active attachment envelope on the Studio canvas (`overboard/viz/studio.js` and `fields.py`).
  6. Ensure unselected missions fall back to base chassis dimensions, maintaining bit-identical output.
- **Target Deliverables / Files**:
  - `overboard/models/robot_model.py`
  - `overboard/core/optimizer.py`
  - `overboard/verification/immrax_validator.py`
  - `overboard/viz/fields.py`
  - `overboard/viz/studio.js`
  - `tests/test_robot_model.py`
- **Dependencies**: KI-054 (field clearance body box model).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Attachments with large center-of-gravity offsets inducing unmodelled tipping or wheel lift during deceleration.
  - *Mitigation*: Include longitudinal CG bounds checking; fail trajectories that exceed pitch-over stability thresholds.

#### 4.4 Adaptive Discretization Mesh & High-Curvature Collocation (Architecture Initiative)
- **Description**: Implement dynamic, non-uniform sample distribution that automatically concentrates collocation points in high-curvature cornering zones while relaxing straightaways.
- **Rationale**: Currently, sample budgets are allocated proportionally to arc length with segment minimums (`get_segment_sample_counts`). Tight, complex chicanes require higher collocation density to resolve Gauss-Legendre quadrature accurately without inflating total NLP decision variable count.
- **Concrete Action Items**:
  1. Develop curvature-adaptive mesh refinement based on seed curvature $\kappa(s)$:
     $$N_{\text{samples}}(s) \propto \int \sqrt{|\kappa(s)|} \, ds$$
  2. Maintain 4-node Gauss-Legendre quadrature across non-uniform sub-intervals.
  3. Benchmark against 32-mission suite to verify whether adaptive meshing reduces solve time or improves tracking precision.
- **Target Deliverables / Files**:
  - `overboard/core/optimizer.py`
  - `tests/test_optimizer.py`
- **Dependencies**: Phase 1 & 2 completion.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Variable sample spacing altering KKT conditioning.
  - *Mitigation*: Enforce hard lower and upper bounds on $\Delta t$ per sample interval.

#### 4.5 WebGL 3D Kinematic & Dynamic Simulator in Browser Studio (Studio Plan)
- **Description**: Build an integrated WebGL 3D simulator within Studio using Three.js and Rapier3D Wasm, rendering robot chassis motion, wheel spin, and mission model interactions in 3D.
- **Rationale**: Documented in `docs/STUDIO_3D_SIMULATOR_PLAN.md` as a far stretch goal. A 3D view allows operators to inspect vertical mechanism clearances and manipulator interactions with field models.
- **Concrete Action Items**:
  1. Load glTF / OBJ robot chassis models with wheel and attachment meshes.
  2. Animate 3D pose trajectory driven by solved `samples` array.
  3. Perform mesh-mesh collision detection between robot attachments and 3D mission models.
- **Target Deliverables / Files**:
  - `overboard/viz/simulator_3d.js`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.css`
- **Dependencies**: Phase 2 obstacle authoring.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Client-side rendering performance degradation on low-end laptops.
  - *Mitigation*: Provide 2D/3D toggle with default remaining 2D Canvas.

#### 4.6 Real-Time On-Hub Dynamic Re-planning Feasibility Study (Research Frontier)
- **Description**: Conduct a formal feasibility study assessing whether lightweight analytical re-planning (e.g., closed-form kinetic frontier generation or linear quadratic tracking adjustments) can execute directly in Pybricks MicroPython during a 20 ms tick.
- **Rationale**: `docs/PROJECT_GOAL.md` strictly divides offline planning from online execution. Investigating whether bounded local evasion or terminal alignment can be evaluated onboard without violating the fixed 20 ms budget will determine whether the fundamental offline invariant can ever be relaxed.
- **Concrete Action Items**:
  1. Benchmark MicroPython floating-point execution times on the SPIKE Prime ARM Cortex-M4 microcontroller.
  2. Measure execution time of a 3-point analytical circular arc fit with dynamic speed scaling.
  3. Publish research whitepaper documenting whether online adjustment preserves or destroys dead-reckoned odometry belief.
- **Target Deliverables / Files**:
  - `docs/research/RQ-C_on_hub_replanning.md`
  - `pybricks_code/benchmark_hub_compute.py`
- **Dependencies**: Phase 1 hardware access.
- **Key Risk Considerations & Mitigations**:
  - *Risk*: On-hub computation overrunning the 20 ms tick, inducing control jitter and odometry failure.
  - *Mitigation*: Hard execution timeout (5 ms budget ceiling); fallback to standard Ramsete reference tracking if budget is exceeded.

#### 4.7 Legacy DriveBase Script-to-Trajectory Semantic Converter & Optimizer (Proposed KI-070 / Stretch)
- **Description**: Develop an intelligent semantic compilation and trajectory optimization engine that ingests legacy Pybricks MicroPython scripts (such as `Snowbotics-2026-2027/rightmaprun.py`), automatically decomposes them into high-speed transit maneuvers versus mission-critical interaction strokes, optimizes the transit geometry into time-optimal, $C^2$-continuous splines via CasADi/IPOPT, and provides dual export options: native OVERBOARD `.traj` files for 2D Ramsete tracking, and refactored standalone Pybricks `.py` code utilizing continuous `drivebase.arc()` and traction-safe `drivebase.settings()` parameters.
- **Rationale**: While Proposed KI-069 allows teams to audit and diagnose the slip risks and duration penalties of their existing Pybricks scripts, teams currently face a tedious, manual process to convert those scripts into OVERBOARD missions. In competitive FLL scripts like `rightmaprun.py`, up to 60% of total run time is expended executing stop-and-spin maneuvers between open-field waypoints (e.g. `straight(575)` $\to$ `turn(-90)` $\to$ `straight(450)` $\to$ `turn(-45)`, and returning home `straight(100)` $\to$ `turn(90)` $\to$ `straight(-1000)`). Conversely, mechanism interactions (e.g., `#knocks the soil door thing down`, `#Alignment:...`, or low-speed speed-split pushes `straight(-150)` $\to$ `settings(straight_speed=75)` $\to$ `straight(-100)` $\to$ `straight(120)`) represent intentional physical tasks where orientation, entry heading, push distance, and speed ceilings must be strictly preserved.
  
  An automated semantic converter bridges the legacy codebase divide by automatically detecting the functional role of each move, collapsing open-field transit chains into continuous racing lines, and preserving action strokes with surgical accuracy.
- **Concrete Architecture & Action Items**:
  1. **Semantic Segmentation Engine (`overboard/converters/legacy_optimizer.py`)**:
     - Analyze the recorded AST command tape from Proposed KI-069 and classify sequential moves into two distinct semantic categories:
       - **Category A: Transit Chains (Collapsible Open-Field Moves)**:
         - Identified by: consecutive straight and turn sequences at default or high speed ($v > 150\,\text{mm/s}$), absence of sign reversals or stall pauses, and context comments indicating transit (e.g. `#coming back to home base`).
         - *Transformation*: Strips the intermediate stop-and-spin constraints, treats intermediate vertex locations as free-heading via-points, and collapses the entire chain into a single $C^2$-continuous trajectory piece solved by CasADi/IPOPT using 4-node Gauss-Legendre collocation.
         - *Benefits*: Shaves 30%–50% of elapsed transit duration, eliminates in-place turn jerk spikes, and ensures continuous wheel force and acceleration (KI-024).
       - **Category B: Pinned Action Strokes (Mission-Critical Manipulations)**:
         - Identified by: low-speed settings ($v \le 100\,\text{mm/s}$, such as `settings(straight_speed=75)`), sign-reversal push-and-retract sequences (`straight(-100)` followed immediately by `straight(120)`), wall-squaring stall touches, and explicit mission comments (`#It pushes the and in...`, `#knocks the soil door thing down`).
         - *Transformation*: Pins starting and ending poses, orientation vectors, approach line geometries, and speed ceilings as rigid boundary conditions (`stop_waypoint_indices`, pinned headings, or Type A/B interaction zones). Preserves the exact physical mechanism engagement intended by the students.
  2. **CasADi/IPOPT Re-Optimization with Boundary Continuity**:
     - Connects optimized transit chains and pinned action strokes using `TrajectoryOptimizer.merge_conditions()`.
     - Guarantees $C^2$ continuity across transitions, preventing torque discontinuities while strictly respecting motor back-EMF curves ($T_{\text{stall}}, \omega_{\text{no-load}}$) and dynamic tire traction limits ($\mu N_i$).
  3. **Dual Export Pipeline (`overboard/converters/pybricks_emitter.py`)**:
     - Provide two turnkey export modes for competition teams:
       - **Mode 1: Native OVERBOARD Trajectory (`.traj`)**:
         - Exports standard JSON trajectory for deployment via `hub_deploy.py` and execution with the onboard 2D Ramsete controller (`ramsete_compact.py`).
         - Validated under Immrax reachability with cryptographic SHA-256 approval.
       - **Mode 2: Refactored Standalone Pybricks Script (`.py`)**:
         - For teams not yet permitted or ready to run the custom OVERBOARD Ramsete bytecode, emits a clean, standalone Pybricks MicroPython file.
         - Replaces awkward stop-and-spin straight/turn combinations with continuous `drivebase.arc(radius, angle)` and `drivebase.curve(radius, angle)` calls that approximate the optimal path geometry.
         - Automatically injects traction-safe, calibrated `drivebase.settings(straight_speed, straight_acceleration, turn_rate, turn_acceleration)` tuples that prevent wheel slip based on the digital twin's friction bounds.
  4. **Studio UI Integration ("Optimize Legacy Script" Wizard)**:
     - In the Proposed KI-069 Pybricks Audit panel, add a prominent **"Optimize to OVERBOARD Trajectory"** button.
     - Displays an interactive segmentation preview on the canvas: Transit Chains highlighted in green (with draggable tolerance envelopes), and Pinned Action Strokes highlighted in orange (with locked boundary pins).
     - Allows operators to toggle move classifications (e.g., clicking an orange stroke to mark it as transit, or pinning a green transit node).
     - Provides instant "Before vs. After" telemetry comparison showing time savings, peak acceleration reductions, and tube contraction.
- **Target Deliverables / Files**:
  - `overboard/converters/legacy_optimizer.py`
  - `overboard/converters/pybricks_emitter.py`
  - `overboard/viz/studio.html`
  - `overboard/viz/studio.js`
  - `docs/STUDIO_UI_INVENTORY.md`
  - `tests/test_legacy_optimizer.py`
  - `tests/test_pybricks_emitter.py`
- **Dependencies**: Proposed KI-069 (Pybricks Script Importer); Phase 2 Item 2.1 (Obstacle avoidance) and Item 2.4 (Wall datum alignment).
- **Key Risk Considerations & Mitigations**:
  - *Risk*: Misclassifying an intentional slow transit move as an action stroke, or smoothing out a deliberate mechanical push into a bypass curve.
  - *Mitigation*: Conservative heuristic default (any move preceded by a speed reduction $\le 100\,\text{mm/s}$ or sign reversal defaults to Pinned Action Stroke) with an interactive visual confirmation toggle in Studio before solve.

---

## 5. Conclusion & Strategic Horizon

Project O.V.E.R.B.O.A.R.D has successfully crossed the threshold from an exploratory robotics experiment to a production-grade, mathematically verified trajectory platform. Its core engineering choices—**the 3-Pillar Unified Trajectory Engine, analytical Kinetic Frontier seeds, Gauss-Legendre quadrature collocation, compiled JAX reachability verification, and cryptographic hardware safety gating**—have been proven sound through relentless empirical testing and decisive pruning of ineffective methods.

The path forward is clear:
1. **Ground the platform in physical hardware reality** by executing the BLE SysId loop on a real SPIKE Prime robot, resolving KI-020, and populating reference hardware datasets.
2. **Elevate usability and safety** by pruning dead levers (`--polish`), adding real-time solve progress streaming (KI-060), and patching test cache invalidation.
3. **Expand planning capabilities** by embedding native obstacle constraints into the CasADi NLP (KI-061), supporting wall datum alignment hybrid reset maps (Type A) to collapse reachability tubes on long competition paths, and closing the feedback loop with automated post-run telemetry ingestion and in-situ mission disturbance profiling (KI-064).

By executing this prioritized roadmap, Project O.V.E.R.B.O.A.R.D will realize its ultimate goal: proving on physical hardware that **precision-first, spread-minimizing reference engineering enables low-cost differential-drive robots to achieve repeatable, competition-winning precision**.
