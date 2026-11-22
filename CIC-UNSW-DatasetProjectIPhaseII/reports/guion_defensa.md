# Guion completo — Phase II defence (10 minutes)

Reference script in English for the final deck (`slides_phase2.pdf`).
Speakers: **Jorjai** slides 1–6 · **Jon** slides 7–11.
The quick bilingual cue sheet is `chuleta_defensa.md`; this file is the continuous
script plus the report details we may need in Q&A.

## Opening — Jorjai (0:00–0:15)

Good morning. We are Jorge Arévalo and Jon González. This is Project I, Phase II:
network-attack detection on synthetic traffic. We will present the data, the
decisions behind the models, and the evidence that tells us when each model is
appropriate.

## 2. Dataset — Jorjai (0:15–1:15)

Phase II asked us to build the dataset ourselves. We generated 36 pcaps with
`gen_traffic`: five clean captures and thirty-one attacks, seven attack patterns
plus benign traffic. The generator is deterministic: the same seed produces the
same pcap, and it opens no socket. The sweep covers bots (1, 5, 20), rate (20–50),
duration (20–300 s), attack start (60–150 s), background (120–330 s) and the seed.

The extractor produced 18,540 flows, and we labelled them twice, binary and
multi-class. The ground truth is the union of the `.labels.csv` files. The
extractor reproduces the session-5 `office-day` reference exactly: 3,397 flows and
1,811 windows, with agreement 1.0 and a maximum absolute difference of 0.0 on the
nine numeric features.

The catch is repetition: those 18,540 rows contain only 2,384 distinct feature
vectors. Eighty-seven per cent of the rows repeat a signature; the largest group is
4,534 identical benign flows, a single 40-byte packet. The labels are heuristic:
three signatures carry more than one attack class and one carries both benign and
attack; consolidating to the majority changes 11.4% of the rows. The memorisation
ceiling is 0.840 for the nine-class task, 0.986 once the two floods are merged, and
0.979 for binary. That is a ceiling for memorisation, not for generalisation.

## 3. Evaluation protocol — Jorjai (1:15–2:15)

That is why the protocol is part of the result. On a random 80/20 split, the
binary tree scores 0.970. Grouped by signature, the same tree scores 0.776. The
gap is duplicate leakage: a random split puts the same signature on both sides.

Our primary protocol is `StratifiedGroupKFold` on the hash of the row: five folds,
five seeds, predictions pooled. All preprocessing — imputer, scaler, the optional
`iat_cv` — is fitted inside each fold. Every experiment uses scikit-learn 1.9.1,
and the delivered pipelines are refit on all 18,540 flows; no score in the report
comes from the data the final model was fitted on.

For the multi-class tree with 15 features, the row-level score is 0.497; one case
per signature gives 0.754; merging the two floods gives 0.857. The task ceiling is
7/9 because two classes keep a single case. Every number we quote states its
protocol: grouped CV, holdout, or cross-group.

## 4. Packet-shape features — Jorjai (2:15–3:15)

For the multi-class task we added four packet-shape features to the extractor:
minimum segment size, packet-length standard deviation, PSH fraction, and the
bytes of the first three packets. They are the four strongest Phase I signals that
were missing from the Phase II extractor.

They raise the row-level multi-class F1 from 0.456 to 0.497 in five of five seeds,
and the signature-level score from 0.751 to 0.754. The binary task is unchanged at
0.776 ±0.001, so the binary model keeps the eleven flow-level features and the
multi-class tree uses all fifteen. The 11-column datasets stay byte-identical; the
extra columns live only in `*_ext.csv`.

## 5. Multi-class tree results — Jorjai (3:15–4:15)

At signature level, six of the nine types reach F1 at least 0.92: benign 0.960,
httpflood 0.990, reflection 1.000, synflood 0.894, dnsrandsub 0.939, beacon 1.000
and icmpflood 1.000. Two classes remain at zero: udpflood and synflooddist. They
occupy one and two signatures, and the majority-per-signature relabelling leaves
one case each; the fold that tests them has never seen them.

Merging the two floods gives 0.857 at signature level, against 0.754. That is a
one-line change to the labeller, not a modelling decision. The row-level score is
still dominated by duplicate flows, which is why we report both levels. The 9×9
confusion matrix is in backup if you want the exact confusions.

## 6. Binary model selection — Jorjai (4:15–5:00)

For the binary task we compared a decision tree, an MLP and a random forest.
Grouped CV gives 0.776, 0.491 and 0.430. The holdout gives 0.970, 0.979 and
0.954. The MLP wins the holdout and loses the grouped protocol; that gap is
exactly the memorisation effect. The tree is the best single binary detector
under the honest protocol.

The tuning we report is the one that was actually run: tree depth 5–20 (flat from
5 to 20), one and two hidden layers on the MLP (two are better, 0.558 against
0.491, but every downstream experiment is built on the one-layer pipeline), three
learning rates (0.487–0.554, smaller than the fold spread) and k = 2, 3, 5, 10
folds (we keep k = 5 and report k = 3 as a sensitivity check). The random forest
is heavier — 93 MB against 0.21 MB for the MLP — without a gain. The rejected
alternatives are in backup: HGB 0.431, log1p MLP 0.489, soft voting 0.432,
stacking 0.367.

## 7. Real office traffic — Jon (5:00–6:30)

Our own data cannot test false alarms. We scored the frozen models on two real
captures of the lab's office network that were never used for training:
`office-quiet` (935 benign flows) and the 824 benign flows of `office-day`, which
also carries 2,573 real attacks — portscan 1,139, synflood 1,186, beacon 176 and
sweep 72.

On `office-day`, the tree flags 2.7% of benign flows and misses 54.8% of the
attacks. The random forest is at 0.4% and 45.2%. The MLP flags 49.9% of benign
flows and misses 4.9% of the attacks. On `office-quiet`, the tree flags 0.2% and
the MLP 51.3%. No threshold repairs the MLP: at 0.995 it still flags 48.8% of the
benign flows, because those flows are confidently classified as attacks. It
learned that a single small packet is an attack, which is true of our background
and false of an office.

That figure is not stable: over five initialisations of the same one-layer recipe,
`office-quiet` FAR is 0, 0, 51.3, 55.1 and 57.3%. A two-layer MLP is less prone to
it (FAR 0–12.9%) but its recall swings from 45% to 93% across seeds. The tree,
which has no random initialisation, stays at 0.2% and 2.7% with 45.2% recall.

Per attack type, the delivered tree recovers 91.7% of the real synfloods and 97.2%
of the sweeps, and 0.5% of the portscans and beacons, which are not in its label
set. Adding the real benign flows is the obvious fix: it works for the MLP (FAR
51.3% → 0.0%, grouped CV 0.491 → 0.556, real attack recall 92.4%, stable over three
initialisations), but it breaks the tree (0.776 → 0.432, benign recall 0.938 →
0.166). We report both numbers and keep the tree trained on our own data; the MLP
variant is documented as the deployment alternative for real traffic.

## 8. Cross-group evaluation — Jon (6:30–7:30)

We also tested the frozen binary MLP at threshold 0.5 on 34 captures from four
other groups: 140,590 flows, no tuning. We predicted before looking at their
parameters; their parameters are stored only to explain errors. Group B sent
per-flow truth and we matched 1,141 of the 1,167 flows we extracted.

Group A: eight pcaps, 18,469 flows, MLP F1 0.886, tree 0.889, FAR 15.3 / 14.1.
Group B: one capture, 1,141 flows, 0.903 / 0.911, FAR 20.0 / 18.3.
Group C: seven captures, 28,267 flows, 0.894 / 0.900, FAR 17.3 / 16.2.
Group D: eighteen captures, 92,713 flows, 0.895 / 0.902, FAR 13.8 / 13.6.

The pooled miss is 0.0% for the MLP and 0.1–0.2% for the tree. The cost is a
false-alarm rate of 14–20%, higher than the 6.2% we get under grouped
cross-validation, because their background is not ours. The clean captures of
those groups are at 15–25% FAR. Group A used rates of 100–200 against our 20–50,
and Group B sent a 120 s capture with 350 background events.

The bottom row of the figure is our own deduplicated 80/20 holdout, not grouped:
it is a reference, not a cross-group result. It shows how much easier our own
holdout is. Retraining on the fifteen features does not change the picture: the
tree stays at 0.889–0.911 and the MLP at 0.886–0.904, with FAR moving by at most
0.2 points on the tree and falling 0.3–0.9 points on the MLP. The session-5 rules
raise 16 alerts on four attack captures and 2 on one clean capture, but their unit
is a window, not a flow, so they are not a per-flow baseline for all seven
patterns.

## 9. Operating point (MLP) — Jon (7:30–8:30)

The operating point is a deployment decision. At 0.5 the model misses 0.0% of
cross-group attacks and flags 17.0% of benign traffic. If we force 5% FAR, the
threshold becomes 0.9999 and the miss rate rises to 40–49%. A nested threshold
gives 1.0, FAR 0.1% and 71% miss. Under our grouped CV the tree flags 6.2% of the
benign flows and misses 28.6% of the attacks; on the deduplicated holdout the same
configuration gives 4.3% and 1.3%. At 6.2%, a network sending 10,000 benign flows
per hour produces about 620 false alarms, which a team can triage but not ignore.

Thresholding alone does not repair the background shift, so we keep 0.5 and report
the trade-off. The real-background test is what makes the false-alarm figure
trustworthy: the same tree flags 0.2% of an office capture, so the 6.2% is a
property of our data.

## 10. Conclusions — Jon (8:30–9:30)

This is the binary task: the delivered tree against the MLP contrast. The tree is
a low-false-alarm filter but misses about half of the real attacks, so it needs
human review. The MLP catches almost all real attacks but flags half of the
benign traffic, so it needs real benign data in training. The operating point is
the deployment decision.

In the NIDS, the tree is the gate, the multi-class tree is the type classifier for
the flows the gate accepts, and the MLP trained with real background is the
alternative gate when the monitored network is not the one we generated traffic
for. The two delivered models take about 0.05 MB and 0.08 MB, train in 3.4 s and
7.0 s, and predict 8.8 and 7.9 ms per 1,000 flows.

Three things would change these numbers in a real deployment: our labels come
from the generator, so part of the multi-class error is two rules claiming the
same flow; the synthetic background is not representative, which the
real-background test quantifies; and the cross-group captures share the
generator's background, so their false-alarm rate does not transfer to a real
network.

Two things remain open: the single-packet background, and the two classes that
keep a single case. The next steps are real benign data in training, the labeller
merge of the two floods, and graph models.

## 11. What we deliver and why — Jon (9:30–10:00)

So, what do we ship? Two decision trees. The binary tree uses 11 features because
it is the best grouped binary detector and stays stable on real background; the
MLP and the random forest lose the grouped protocol. The multi-class tree uses 15
features because six of the nine types reach F1 ≥ 0.92 at signature level; the two
that remain are structurally unreachable.

The MLP is the contrast model: 95.1% real recall but 0–57% real FAR; it is not
one of the two deliverables. The two files are `p2_binary_tree.pkl` and
`p2_multi_tree_ext.pkl`. `predict2.py` turns a feature CSV into predictions; the
baseline uses `p2_binary_mlp.pkl`, and the robust variant adds `iat_cv`.

Thank you. Questions?

## Q&A bank (short answers)

- **Why generated traffic?** We control the labels and can test on other groups'
  captures. The generator is deterministic and opens no socket.
- **Why grouped CV?** 18,540 rows, 2,384 signatures, 87% duplicates; a random
  split reuses the same flow on both sides. `StratifiedGroupKFold` on the row hash
  keeps identical flows in the same fold.
- **Why the tree and not the MLP or RF?** Grouped CV 0.776 vs 0.491 vs 0.430; the
  MLP memorises the random split and the RF is 93 MB without a gain.
- **Why 11 features for binary and 15 for multi-class?** The four extra features
  do not change binary (0.776 ±0.001); they raise multi-class row-level
  0.456→0.497 and signature 0.751→0.754.
- **Why do udpflood and synflooddist get F1 = 0?** One signature each after the
  majority relabelling; the fold that tests them has never seen them. The
  structural ceiling is 7/9.
- **Why not tune the threshold?** Forcing 5% FAR needs 0.9999 and misses 40–49% of
  cross-group attacks; nested CV misses 71%.
- **Why deliver the tree if the MLP has higher recall?** The tree is stable and
  deterministic with 0.2–2.7% real FAR; the MLP ranges 0–57% across seeds.
- **What if we add real benign data?** It fixes the MLP (0% FAR, 0.556 grouped CV,
  92.4% real recall) but breaks the tree (0.776→0.432, benign recall
  0.938→0.166). We report both and keep the tree trained on our data.
- **How did you use AI?** A coding assistant for routine code (pipeline structure,
  plotting, LaTeX) after we decided the design; models, sample sizes, metrics and
  exclusions are our own. We re-ran every number and figure locally.
- **What would you do with more time?** Real benign data in training, the labeller
  merge of the two floods, and graph models.
- **Is it deployable?** As a triage filter with human review; not as an autonomous
  classifier.
- **Phase I vs Phase II?** On CIC-UNSW, 76→10 features costs −0.006 F1; RF shrinks
  from 328 MB to 93 MB and the 10-feature MLP reaches 0.968 with 0.21 MB. The other
  direction is asymmetric: Phase I models collapse on our traffic (their tree
  flags 97.2% of clean captures, their MLP gives p(benign)=1.0), while our tree
  flags 14.0%. Their extractor also segments differently (37 vs 73 flows).

## Backup pointers

If the question goes deeper, open the backup slides: cascade, multi-class per
class, multi-class confusion matrix, alternatives tried, autoencoder, Phase I vs
Phase II, why 11 features, choosing k, cross-group detail, operating point, rules
baseline, labeller validation, drift, features and correlation, and the
non-tabular sweep.
