# Course slides (sessions 1–8)

Official *Cyber track* slides for the *Artificial Intelligence in Cybersecurity*
course, kept here as the reference material for both projects. Theory and
practical decks are separate files. File names were normalised on import
(`session-NN-theory.pdf`, `session-NN-practical.pdf`); the original downloads had
mixed prefixes, capitalisation and spacing.

| Session | File | Title | Contents |
|---|---|---|---|
| 1 | `session-01/session-01-theory.pdf` | Threat Landscape and the Security Detection Problem | CIA triad, threat actors, attack surface vs. vector, cyber kill chain, MITRE ATT&CK, detection problems and their labelled examples, traffic-to-flows, precision, recall, false-positive rate, base-rate problem |
| 1 | `session-01/session-01-practical.pdf` | Network background (practical) | Ethernet / IPv4 / TCP / UDP headers, frames, `caplen` and FCS, addresses and ports, reading a PCAP with libpcap in C |
| 2 | `session-02/session-02-theory.pdf` | Packets to Flows | Why detection works on flows, flow definition, forward/backward direction, start/update/close (timeout, FIN, RST), flow-export formats, what a flow record can and cannot see |
| 2 | `session-02/session-02-practical.pdf` | Packets to Flows (practical) | Canonical 5-tuple key with ordered endpoints, hash table with linear probing, flow table lifecycle in C |
| 3 | `session-03/session-03-theory.pdf` | Flows to Features | Packet capture vs. flow export vs. logs, per-flow features and edge cases, per-host windows over time, percentile baseline and its false-alarm cost, sensor errors |
| 3 | `session-03/session-03-practical.pdf` | Flows to Features (practical) | 4096-slot flow table, 60 s idle sweep, 30 s per-host windows, quiet-traffic profile |
| 4 | `session-04/session-04-theory.pdf` | Features to Behaviour | TCP connection as a state sequence, horizontal/vertical/slow scans, SYN flood, beacons (interval, jitter, coefficient of variation), DNS sequences, threshold detectors, precision and recall |
| 4 | `session-04/session-04-practical.pdf` | Features to Behaviour (practical) | `nids.conf` thresholds, portscan / sweep / synflood window rules, end-of-capture beacon rule, alert grouping into incidents |
| 5 | `session-05/session-05-theory.pdf` | The Mini-NIDS | NIDS stages and their interfaces, signature vs. anomaly detection, passive vs. inline, live capture and packet loss, alert floods, evasion, labelled tables and their problems |
| 5 | `session-05/session-05-practical.pdf` | The Mini-NIDS (practical) | Full tool: options, `alerts.csv` / `alerts.txt`, 30 s incident grouping, label column, BPF filter, packet counters, PCAP and live interface with the same code |
| 6 | `session-06/session-06-theory-1-attacks.pdf` | Denial of Service: Attacks (Theory 1) | Exhausted resources and attack taxonomy, L3/L4 floods, protocol-state exhaustion, reflection and amplification factor, DNS and application-layer attacks, control plane and hardware, catalogue |
| 6 | `session-06/session-06-theory-2-botnets-defence.pdf` | Denial of Service: Botnets and Defence (Theory 2) | Botnet life cycle, DDoS-for-hire, Mirai, notable attacks, detection from flow data, mitigation, where ML helps and fails, ML as an attack target |
| 6 | `session-06/session-06-practical.pdf` | Testing Against DoS Traffic (practical) | `gen_traffic` patterns and options, synthetic PCAPs, RFC 5737 addresses and `.example` domain, blind spots of the detector on distributed attacks |
| 7 | `session-07/session-07-theory.pdf` | Malware as Data | Static vs. dynamic analysis, packing and obfuscation, byte histogram and byte-image representations, why raw bytes favour deep learning, public datasets and their limits, evaluation failure modes, extraction pipelines |
| 7 | `session-07/session-07-practical.pdf` | Reading a Malware Feature Set (practical) | `malware_features.csv`: class balance, separability and its source, the packer shortcut, leakage through collection date |
| 8 | `session-08/session-08-theory.pdf` | Generative Evasion | Detection as a discriminator, generator vs. adversarial example (no joint training), feature space vs. problem space, attacker constraints (source count, rate, protocol validity), the query-based search loop, low-and-slow vs. spreading the load, the two-dimensional rate/source boundary, rule updates and their cost, timescales, information asymmetry, transferability |
| 8 | `session-08/session-08-practical.pdf` | Searching for an Evasive Attack (practical) | No new code: sessions 4–5 `nids` plus session 6 `gen_traffic`. Generate a caught synflood, then evade the same rule twice — a rate low enough to stay under `synflood_unanswered` inside one 30 s window, and `--bots N --spoof` until the per-source count drops below it. Compare raw SYN totals, not just `alerts.csv`, and propose a rule change with its false-positive cost |

The AI-track notebooks are in

[`../notebooks/Adversarial_Examples_Intro.ipynb`](../notebooks/Adversarial_Examples_Intro.ipynb):
random noise vs. FGSM vs. PGD (untargeted and targeted), gradients with respect
to the input, transferability, adversarial training and the robustness/accuracy
trade-off. It uses Fashion-MNIST and PyTorch and downloads its data on first run.

[`../notebooks/Reinforcement_Learning_Intro.ipynb`](../notebooks/Reinforcement_Learning_Intro.ipynb):
trial-and-error learning, starting with a random agent on a 5×5 grid world, then
Q-learning, exploration (ε-greedy) and its cost, reward design and its
unintended solutions, tabular limits pushing to a DQN (replay buffer and target
network) and run-to-run noise. It uses `gymnasium` (installed on first run) and
PyTorch.

The theory deck itself makes the link: session 8 of the cyber track is the same
evasion problem as the AI track's adversarial examples, found by parameter
search instead of by gradient.
