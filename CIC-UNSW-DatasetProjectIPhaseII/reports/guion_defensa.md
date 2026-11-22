# Guion completo — Phase II defence (10 minutes)

Reference script in English for the final deck (`slides_phase2.pdf`).
Speakers: **Jorjai** slides 1–6 · **Jon** slides 7–11.
The quick bilingual cue sheet is `chuleta_defensa.md`; this file is the continuous
script to rehearse from.

## Opening — Jorjai (0:00–0:15)

Good morning. We are Jorge Arévalo and Jon González. This is Project I, Phase II:
network-attack detection on synthetic traffic. We will present the data, the
decisions behind the models, and the evidence that tells us when each model is
appropriate.

## 2. Dataset — Jorjai (0:15–1:15)

Phase II asked us to build the dataset ourselves. We generated 36 pcaps with
`gen_traffic`: seven attack patterns plus benign traffic. The extractor produced
18,540 flows, and we labelled them twice, binary and multi-class. The labels
match the session-5 reference exactly: 3,397 of 3,397 flows.

But the important property is this: those 18,540 rows contain only 2,384 distinct
feature vectors. Eighty-seven per cent of the rows repeat a signature; five
behaviours are three quarters of the data, and the largest group is 4,534
identical benign flows. So a random split does not measure generalisation; it
measures memorisation.

## 3. Evaluation protocol — Jorjai (1:15–2:15)

That is why the protocol is part of the result. On a random 80/20 split, the
binary tree scores 0.970. Grouped by signature, the same tree scores 0.776.

For the multi-class tree with 15 features, the row-level score is 0.497; one case
per signature gives 0.754; merging the two floods gives 0.857. The task ceiling
is 7/9 because two classes keep a single case. Every number we quote states its
protocol: grouped CV, holdout, or cross-group.

## 4. Packet-shape features — Jorjai (2:15–3:15)

For the multi-class task we added four packet-shape features to the extractor:
minimum segment size, packet-length standard deviation, PSH fraction, and the
bytes of the first three packets. They are the four strongest Phase I signals
that were missing from the Phase II extractor.

They raise the row-level multi-class F1 from 0.456 to 0.497 in five of five
seeds, and the signature-level score from 0.751 to 0.754. The binary task is
unchanged.

## 5. Multi-class tree results — Jorjai (3:15–4:15)

At signature level, six of the nine types reach F1 at least 0.92: benign 0.960,
dnsrandsub 0.939, synflood 0.894. Two classes remain at zero: udpflood and
synflooddist. They occupy one and two signatures, and the majority-per-signature
relabelling leaves one case each; the fold that tests them has never seen them.

Merging the two floods gives 0.857. That is a one-line change to the labeller,
not a modelling decision.

## 6. Binary model selection — Jorjai (4:15–5:00)

For the binary task we compared a decision tree, an MLP and a random forest.
Grouped CV gives 0.776, 0.491 and 0.430. The holdout gives 0.970, 0.979 and
0.954. The MLP wins the holdout and loses the grouped protocol; that gap is
exactly the memorisation effect. The tree is the best single binary detector
under the honest protocol. The multi-class model uses the same tree with the
15-feature extractor.

## 7. Real office traffic — Jon (5:00–6:30)

Our own data cannot test false alarms. We scored the frozen models on a real
office capture.

On `office-day`, with 824 benign flows and 2,573 real attacks, the tree flags
2.7% of benign flows but misses 54.8% of the attacks. The MLP flags 49.9% of
benign flows and misses 4.9% of the attacks. On `office-quiet`, with 935 benign
flows and no attacks, the tree flags 0.2% and the MLP 51.3%.

The trade-off is explicit: the tree is conservative, the MLP is aggressive.

## 8. Cross-group evaluation — Jon (6:30–7:30)

We also tested the frozen binary model on 34 captures from four other groups:
140,590 flows, no tuning. The mean per-capture macro-F1 is 0.89, false alarms are
14–20%, and the pooled miss is 0.0%. We predicted before looking at their
parameters; their parameters are stored only to explain errors. The bottom row
is our own deduplicated 80/20 holdout, not grouped: it is a reference, not a
cross-group result. The small captures, beacon and some icmpflood, are where the
per-capture F1 falls.

## 9. Operating point (MLP) — Jon (7:30–8:30)

The operating point is a deployment decision. At 0.5 the model misses 0.0% of
cross-group attacks and flags 17.0% of benign traffic. If we force 5% FAR, the
miss rate rises to 45.5%. A nested threshold gives 71.4% miss. Thresholding
alone does not repair the background shift, so we keep 0.5 and report the FAR.

## 10. Conclusions — Jon (8:30–9:30)

This is the binary task: the delivered tree against the MLP contrast. The tree is
a low-false-alarm filter but misses about half of the real attacks, so it needs
human review. The MLP catches almost all real attacks but flags half of the
benign traffic, so it needs real benign data in training. The operating point is
the deployment decision.

Two things remain open: the single-packet background, and the two classes that
keep a single case. The next steps are real benign data in training, the
labeller merge of the two floods, and graph models.

## 11. What we deliver and why — Jon (9:30–10:00)

So, what do we ship? Two decision trees. The binary tree uses 11 features because
it is the best grouped binary detector and stays stable on real background; the
MLP and the random forest lose the grouped protocol. The multi-class tree uses 15
features because six of the nine types reach F1 ≥ 0.92 at signature level; the two
that remain are structurally unreachable.

The MLP is the contrast model: 95.1% real recall but 0–57% real FAR; it is not
one of the two deliverables. The two files are `p2_binary_tree.pkl` and
`p2_multi_tree_ext.pkl`.

Thank you. Questions?

## Q&A bank (short answers)

- **Why generated traffic?** We control the labels and can test on other groups'
  captures.
- **Why grouped CV?** 18,540 rows, 2,384 signatures, 87% duplicates; a random
  split reuses the same flow on both sides.
- **Why the tree and not the MLP or RF?** Grouped CV 0.776 vs 0.491 vs 0.430; the
  MLP memorises the random split and the RF is heavier without a gain.
- **Why 11 features for binary and 15 for multi-class?** The four extra features
  do not change binary; they raise multi-class row-level 0.456→0.497 and
  signature 0.751→0.754.
- **Why do udpflood and synflooddist get F1 = 0?** One signature each after the
  majority relabelling; the fold that tests them has never seen them.
- **Why not tune the threshold?** Forcing 5% FAR misses 45.5% of cross-group
  attacks; nested CV misses 71.4%.
- **Why deliver the tree if the MLP has higher recall?** The tree is stable and
  deterministic with 0.2–2.7% real FAR; the MLP ranges 0–57% across seeds.
- **How did you use AI?** LLMs for drafting and review; every number was checked
  against the artefacts with `check_report.py`.
- **What would you do with more time?** Real benign data in training, the
  labeller merge of the two floods, and graph models.
- **Is it deployable?** As a triage filter with human review; not as an
  autonomous classifier.

## Backup pointers

If the question goes deeper, open the backup slides: cascade, multi-class per
class, multi-class confusion matrix, alternatives tried, autoencoder, Phase I vs
Phase II, why 11 features, choosing k, cross-group detail, operating point, rules
baseline, labeller validation, drift, features and correlation, and the
non-tabular sweep.
