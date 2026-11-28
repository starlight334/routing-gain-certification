# Certifying Routing Gain under Partial Identification: Sharp Intervals, Finite-Label Audits, and a Linear-Program Lower Bound

Xiaoan Liu$^{1}$, Yuemin Xu$^{1,*}$

$^{1}$ School of Basic Medical Sciences, Gansu Medical College, Pingliang, Gansu, China

Correspondence: jizhuwodeshe@163.com

ORCID: Xiaoan Liu 0009-0009-2516-7476; Yuemin Xu 0009-0000-3779-1772

## Abstract

A routing rule switches cases from a base model to a second model when the two predictions disagree. Whether the switch raises accuracy is a partial-identification question: the counts a team can estimate before deployment do not pin the gain down. We show that the two marginal error rates, the pairwise error rate, and the switch-set size leave it unidentified, and we build three objects on that fact. Many full eight-cell tables agree with the same counts and give different gains. We derive the narrowest identification interval for the gain of a fixed routing rule. No narrower interval can contain every gain compatible with the counts, and each endpoint is reached by a concrete table. Three results follow. The interval is the projection of a linear program over the switch set, which makes it computable for any cell. A finite-label interval built from the same counts holds its nominal coverage at every budget, and a linear-program certificate bounds the width of any procedure that keeps coverage on the same populations, and the interval is asymptotically conservative with a closed-form constant relative to the normal-theory width (Section 4.4). The confidence rule that defines the switch set changes both the switch set and the decision, so the definition belongs to the estimand rather than to preprocessing. We call the shared error mass $q_{AB}$ the common blind-spot mass. The name is operational; it does not by itself identify a causal imaging or biological mechanism. We define directional complementarity, $r_{B\to A} = a$ and $r_{A\to B} = b$, and prove the identity $\Delta_C = D(r_{B\to A\mid C} - r_{A\to B\mid C})$ that connects shared errors, conditional repair, and routing gain. The inputs are estimated from a labeled validation set; the identification step uses no new labels, and labels are spent only on the cells sent to audit. The pathology data used below illustrate the language rather than support a clinical claim: the cells are patch-level, the collections are public benchmarks, and no patient-level split is available. The evidence falls on two dimensions: a measurement dimension (no labels, validation table, labels from audit, full labels) and an assumption dimension (for example, non-harmfulness). Each step measures something different and carries a different verification cost. More observations and stronger assumptions can both shrink the interval, but they do different things and carry different verification costs. Certification-first routing turns the interval into an action. The rule deploys when the whole interval is above a threshold, rejects when the whole interval is below it, and audits when the interval crosses it. On 36 directed model-pair cells from two public tissue collections, one of which we evaluate under two renderings, the rule certifies 13 gains, rejects 7, and sends 16 to audit (collect labels on selected cases) at a zero gain threshold. A confidence-definition check shows that the $\tau = 0.02$ policy is stable under rank normalization of confidence, and that dropping confidence changes the observed switch set. The same interval and the same rule apply to any switch set, whatever the model pair and whatever the task.

**Keywords:** model fusion; error complementarity; shared error mass; partial identification; certification; routing; medical AI

## 1. Introduction

A second model is worth deploying only if it corrects cases where the first one fails. When the two predictions disagree, a hospital can switch from the first model to the second on a switch set $C$. The rule is easy to state, but whether it raises accuracy on new cases is rarely tested before deployment. The deployment question is not which model is more accurate; it is whether the gain of the switch rule is identified by the data available before deployment. The shared part of the two error masses is $q_{AB}$.

Three consequences follow. First, the four observed counts do not identify the gain. The same marginal error rates, pairwise error rate, and switch-set size can support deploy, audit, or reject. The estimand is therefore an interval, not a point. Second, a more accurate second model can be less deployable. A valid eight-cell table shows a second model that is more accurate overall but adds more errors than it repairs on the switch set. This reversal is a property of the identification problem; we do not observe it in the 36 cells studied here. Third, a narrower interval is not automatically a better basis for a decision. It may come from a stronger assumption, or from a sampling interval with poor coverage. Width alone cannot justify a decision.

We do not propose a new fusion architecture. We give a decision language: an interval over possible joint tables, a deploy/reject/audit action, and a label budget for audits. The rest of the paper shows what this language buys and what it costs.

> **Three terms used below.** *Identification* asks what the four counts can and cannot pin down. A decision is *certified* when every full table consistent with the counts gives the same side of the threshold. An *audit* collects labels on selected cases to narrow the interval.

![Figure 1](figures/fig1_deployment_paradox.png)

**Figure 1.** Two models may fail on different cases yet share a large error mass. Model A makes stain and nucleus errors; Model B makes texture and deep-feature errors. Blur, tissue folds, and label ambiguity can defeat both. The repairable region is the part one model can fix in the other. Complementarity is not certification: a deployer needs a gain interval, not a promise of diversity. Conceptual illustration; categories are examples, not measured.

## 2. Related Work

### 2.1 Ensembles, mixture of experts, and routing

A large literature asks how to combine models. Bagging, boosting, and random forests combine many base predictors [04,05,26]. Mixture-of-experts models assign each input to an expert through a gate, so the gate is input-dependent rather than a fixed rule [13,14]. The router in this paper is given rather than learned; the question is what its measured gain is allowed to certify. Learning-to-defer methods learn when to hand a case to an expert. Ensembles are fitted on training data and evaluated on held-out cases [04,05]; a mixture-of-experts gate is trained jointly with its experts [13,14]; learning-to-defer learns a deferral policy and is evaluated on held-out cases [18,20]. That line studies consistency of surrogate objectives [20], and the deferral framework itself goes back to [18]. They usually assume that the gain of the combination is defined and can be estimated from a test set.

Our question comes before that step. We ask whether the gain of a fixed routing rule is identified by the four counts that a deployer can estimate from a labeled validation set before deployment. The contribution is not another combination rule. It is a statement of what such counts can and cannot certify, together with the decision layer that follows. A test-set gain is an estimate for one full table. It is not a statement about all full tables that agree with the observed counts. The distinction matters when the validation set is small, when labels are scarce, or when the deployment population differs from the validation population.

### 2.2 Co-training, multi-view learning, and error complementarity

Co-training uses two views of the same input to label unlabeled data [02,21]. Multi-view learning assumes that the views are conditionally independent or complementary. Diversity measures such as disagreement, the Q-statistic, and Cohen's kappa describe how often two classifiers differ [16]. These tools are useful for describing error patterns. They do not tell us the mass that one model can repair in the other, and they do not identify the gain of a fixed routing rule. In particular, a diversity measure alone cannot identify the conditional repair mass inside the switch set; the marginal and joint error rates together identify only the global mass of cases that one model gets right and the other gets wrong.

Complementarity itself is directional and protocol-dependent. A model is complementary to another model only relative to a target error event and a deployment rule. B may repair A on one subset of cases while A repairs B on a different subset, and the two masses need not be equal. We make this dependence explicit in Section 3.1 and use it to link shared errors to the routing gain.

We do not claim to solve co-training convergence or to prove that two views are independent. We add a prior question: is the collaboration gain certifiable from the evidence available before deployment? A positive answer can justify a deployment. A negative answer can justify an audit or a rejection.

### 2.3 Partial identification and risk certification

Partial identification studies what can be learned when the target is not point identified. Fréchet [09] and Hailperin [11] bound the probability of a logical function of events from the marginal events; Boros and Prékopa [03] give closed-form bounds for the probability that at least $r$ of $n$ events occur; Dobra and Fienberg [06] bound cell entries of contingency tables given their margins; Manski [19] treats such bounds as the object of inference. Conformal prediction gives distribution-free coverage under exchangeability [01,23]. Calibration and deep ensembles are common ways to estimate model uncertainty [10,17,22], but, as Section 3 shows, none of them constrains the joint error table. These lines of work show that a valid statement can be an interval, a bound, or an abstention rather than a point.

We use the same logic, but we apply it to the gain of a multi-model routing rule, and we add three things that the bound literature does not give for this object: the interval as an explicit linear program, a finite-label interval whose coverage holds at every budget, and a certificate on how narrow any such interval can be. The object is the difference between the risk of the base model and the risk of the rule. The observed information is the pairwise error table and the size of the switch set. The output is the narrowest identification interval and a deploy, reject, or audit action. Existing work optimizes collaboration under specified assumptions; we audit whether the collaboration gain is identified under the information available before deployment.

## 3. Theory

### 3.1 Setting and notation

Let A and B be two classifiers. Each case has a label in one of $K$ classes. In our data $K = 9$. The theory below assumes $K \ge 3$. A classifier is either right or wrong on a case. Let $E_A$ be the event that A is wrong, and let $E_B$ be the event that B is wrong. We write $E_A^c$ for the event that A is right, and $E_B^c$ for the event that B is right. The error rates are $q_A = P(E_A)$ and $q_B = P(E_B)$. The shared error rate is $q_{AB} = P(E_A \cap E_B)$. Throughout, $q_A$, $q_B$, $q_{AB}$, and $D$ are population quantities for the validation population. In practice they are estimated from a labeled validation set. The rule uses no labels on the deployment population. When we say zero new labels, we mean zero labels beyond that validation table.

A fixed routing rule R uses A on some cases and B on the other cases. The rule switches from A to B on a set $C$. The set $C$ is observed: the rule is a function of the predictions and the confidence scores, not of the labels. Let $D = P(C)$. We write $A\to B$ for a rule that uses A as the base model and switches to B on $C$. In prose we say that the rule switches from A to B. The rule uses B on C and A outside C. The risk of A is $P(E_A)$. The risk of the rule is $P(E_A \cap C^c) + P(E_B \cap C)$. The gain of the rule is

$$ \Delta_C = P(C \cap E_A) - P(C \cap E_B). (1) $$

A positive $\Delta_C$ means the rule removes more errors than it adds. A negative $\Delta_C$ means the rule adds more errors than it removes. When $C$ is fixed, we write $\Delta$ for $\Delta_C$.

Define the directional repair masses

$$ r_{B\to A} = P(E_A \cap E_B^c) = a, \quad r_{A\to B} = P(E_A^c \cap E_B) = b. (2) $$

The mass $r_{B\to A}$ is the part of A's error mass that B does not share. The mass $r_{A\to B}$ is the part of B's error mass that A does not share. The shared mass $q_{AB}$ is the common blind-spot mass. The name is operational: it is the joint error mass, not a proven image artifact or biological mechanism. The three numbers satisfy $q_A = a + q_{AB}$ and $q_B = b + q_{AB}$.

Complementarity is not one number. It is directional and conditional on the rule. Let

$$ r_{B\to A\mid C} = P(E_A \cap E_B^c \mid C), \quad r_{A\to B\mid C} = P(E_A^c \cap E_B \mid C) (3) $$

be the directional repair masses inside the switch set. The realized gain is the difference of the two conditional masses, scaled by the size of the switch set.

**Proposition 1 (Directional decomposition).** With the notation above,
$$ \Delta_C = D (r_{B\to A\mid C} - r_{A\to B\mid C}). (4) $$
The quantities $r_{B\to A\mid C}$ and $r_{A\to B\mid C}$ are conditional repair masses: the probability, given $C$, that one model is wrong and the other is right. They are not marginal error rates, and they are not ratios. The identity is exact for every compatible table.

*Proof.* Both sides equal $s_{10} - s_{01}$: $s_{10} = D r_{B\to A\mid C}$ and $s_{01} = D r_{A\to B\mid C}$. ∎

The decomposition separates four objects that are often conflated. The common blind-spot mass $q_{AB}$ is a property of the two models. The potential repair masses $a$ and $b$ are properties of the two models over the whole validation population. The conditional masses $r_{B\to A\mid C}$ and $r_{A\to B\mid C}$ are properties of the pair together with the routing rule. The realized gain $\Delta_C$ is the difference between those two conditional masses. A pair can have a large potential repair mass and still have a small or negative routing gain if the rule switches on the wrong cases.

A table of the four objects may help:

**Decomposition diagram.** Four objects in the routing-gain decomposition. The left pair describes what the models offer over the population. The right pair describes what the fixed switching rule realizes.

![Decomposition diagram: Four objects in the routing-gain decomposition](figures/table1_decomposition_infographic.png)

On C, the rule switches only when the two predictions differ. Therefore, A and B cannot both be right on C. This single fact drives the result. Table 2 shows the eight cells of the full table.

**Table 2.** The eight cells of the full error table. Inside C, the both-right cell is zero because the rule switches only when the predictions differ. The notation follows the text.

| A | B | inside C | outside C |
|---|---|---|---|
| right | right | 0 | $t_00$ |
| right | wrong | $s_01$ | $t_01$ |
| wrong | right | $s_10$ | $t_10$ |
| wrong | wrong | $s_11$ | $t_11$ |

The sums are

$$ D = s_01 + s_10 + s_11, (5) $$

$$ q_A = s_10 + s_11 + t_10 + t_11, (6) $$

$$ q_B = s_01 + s_11 + t_01 + t_11, (7) $$

$$ q_{AB} = s_11 + t_11. (8) $$

The gain depends only on the two inside cells where exactly one model is right:

$$ \Delta = s_10 - s_01. (9) $$

The both-wrong mass $s_11$ cancels. The shared-error mass does not enter the gain directly. It enters through the caps that it puts on $s_10$ and $s_01$. Since $s_10$ is part of $a$ and $s_01$ is part of $b$, we have $0 \le s_10 \le a$ and $0 \le s_01 \le b$. Also $s_11 \le q_{AB}$. These three caps, together with $s_01 + s_10 + s_11 = D$, define all full tables that agree with the observed counts.

### 3.2 The identification interval

The main result is an interval that contains exactly the gains compatible with the observed counts. We call it sharp because no narrower interval can contain every compatible gain; "sharp" is not a claim about statistical precision.

**Theorem 1.** Fix the observed values $q_A$, $q_B$, $q_{AB}$, and $D$. Assume $K \ge 3$ and the table is feasible: $q_A + q_B - q_{AB} \le 1$, $0 \le q_{AB} \le min(q_A, q_B)$, $max(0, q_A + q_B - 1) \le q_{AB}$, and $D \le q_A + q_B - q_{AB}$. Define $a = q_A - q_{AB}$ and $b = q_B - q_{AB}$. The set of gains that are compatible with these values is the interval $[\Delta_{lo}, \Delta_{hi}]$, where

$$ \Delta_{hi} = min(D, a) - max(0, D - q_A), (10) $$

$$ \Delta_{lo} = -min(D, b) + max(0, D - q_B). (11) $$

Both endpoints are attainable, and every value between them is attainable. No interval with a smaller width contains all compatible gains.

**Scope of the theorem.** The result is conditional on six things: (i) $C$ is fixed before labels are seen; (ii) $C$ is defined by prediction disagreement and a confidence rule, not by labels; (iii) $C$ is a disagreement set, so the both-right cell is impossible; (iv) $K \ge 3$; (v) $q_A$, $q_B$, $q_{AB}$, and $D$ are exact population values for the validation population; and (vi) the target is the gain of the fixed switching rule relative to A. The theorem does not cover learning $C$, selecting the pair on the same labels, training a gate, optimizing a continuous confidence threshold, or routing among more than two models. We treat pair selection separately in Section 5.4.

The interval is conditional on the validation table. The four counts are treated as known; the interval does not include sampling error in the table itself. A full finite-sample confidence region over $q_A$, $q_B$, $q_{AB}$, and $D$ is a separate problem and is left to future work. The audit experiment in Section 5.3 adds sampling error only for labels drawn on $C$, not for the table.

The second feasibility condition is not an extra assumption about the data-generating process. It follows from the definition of the switch set. On $C$, the two predictions differ, so at least one model is wrong. Therefore, every case in $C$ belongs to $E_A \cup E_B$, and $D \le P(E_A \cup E_B) = q_A + q_B - q_{AB}$. A table that violates this inequality cannot come from a disagreement-based switch set. The first group of conditions is bookkeeping: $q_{AB} \le min(q_A, q_B)$ because the joint event is contained in each marginal event, and $q_{AB} \ge q_A + q_B - 1$ because the union of two events cannot exceed one. A cell that violates them is not a probability table.

The condition $K \ge 3$ also matters. With two classes, if both models are wrong, they must predict the same wrong class. On $C$ the predictions differ, so the both-wrong cell is empty. The formula above still gives a valid interval, but it is conservative. The sharp binary interval is narrower; we give it in Appendix A. The tissue collections in this paper have nine classes, so the theorem applies to them.

We give the proof in Appendix A. Here we explain the result and the three cases behind the formula. To make the gain as large as possible, we want $s_10$ large and $s_01$ small. The constraints limit how far we can go. There are three cases.

1. If $D \le a$, we can put all of C into the cell where B repairs A: $s_10 = D$, $s_01 = 0$, $s_11 = 0$. The gain is $D$.
2. If $a < D \le q_A$, we put $s_10 = a$ and $s_11 = D - a$, with $s_01 = 0$. This is feasible because $D - a \le q_{AB}$. The gain is $a$.
3. If $D > q_A$, we put $s_10 = a$ and $s_11 = q_{AB}$. The rest of C must be $s_01 = D - a - q_{AB}$, because the both-wrong cell is full. The gain is $a - (D - a - q_{AB})$, which equals $min(D, a) - (D - q_A)$.

These three cases give the upper endpoint. The lower endpoint is symmetric, with the roles of A and B exchanged. The constructions use only cells that are allowed by the observed table. Therefore, each endpoint is a real compatible gain, not a bound that is approached but never reached. Since the possible-table set is a polytope and the gain is a linear function, the projection is an interval. Any interval that contains the projection must contain both endpoints. This is why no narrower interval can contain every compatible gain.

In many cells, the formula is simpler. If $D \le q_A$ and $D \le q_B$, then both maxima are zero and

$$ \Delta_{hi} = min(D, a), \Delta_{lo} = -min(D, b). (12) $$

We call this the small-switch regime, $D \le q_A$ and $D \le q_B$. It holds in 12 of the 36 cells in our data. In the other cells, the switch set is large relative to the error rates, and the extra terms matter.

The interval can lie entirely above zero, entirely below zero, or cross zero. If $\Delta_{lo} > 0$, the rule helps under every compatible law. If $\Delta_{hi} < 0$, the rule hurts under every compatible law. If $\Delta_{lo} \le 0 \le \Delta_{hi}$, the sign is not identified. The interval does not say which law is true. It says which laws are compatible with the counts.

The conditions are one object rather than four. Let $a = q_A - q_{AB}$,
$b = q_B - q_{AB}$ and $c = q_{AB}$. A law compatible with the table is a triple
$(s_{10}, s_{01}, s_{11})$ with $0 \le s_{10} \le a$, $0 \le s_{01} \le b$, $0 \le s_{11} \le c$ and
$s_{10} + s_{01} + s_{11} = D$, and the gain is $\Delta = s_{10} - s_{01}$. The last of these inequalities is what makes the box non-empty; the other three say that
$(a, b, c)$ can come from a table at all. Together they are compatibility conditions on
the population, not four independent tests: a table that violates one of them is not a table
that any law could generate, and a table estimated from a sample can violate one only because
the estimates disagree with each other. Two consequences are used below. The interval is the
whole of $[-D, D]$ if and only if $a \ge D$ and $b \ge D$: then both exclusive masses can absorb
the entire switch set and the labels buy nothing. And the interval is a point when $a = b = 0$,
that is, when every switch-case fails both models; then $\Delta = 0$ however the labels fall. Both
readings are verified against the 36 cells and against 1,073 synthetic tables drawn from
self-consistent counts, with no exception.

### 3.3 Shared-error mass limits certifiable repair

The shared-error mass $q_{AB}$ is the mass of cases where both models fail. It enters the theorem through $a$ and $b$. A large shared mass leaves little exclusive mass for either model. In the limit $q_{AB} = q_A = q_B$, we have $a = b = 0$. Then $s_10 = s_01 = 0$ for every compatible law, and $\Delta = 0$. The errors are nested: B is wrong only where A is wrong. Switching cannot repair anything in this case.

The shared mass is an operational quantity. A large $q_{AB}$ does not prove that the two models fail for the same image artifact, label error, or biological reason. It only says that their errors overlap in the validation population. The same overlap can arise from different causes, and the present data do not separate them.

At the other extreme, $q_{AB} = 0$. Then $a = q_A$, $b = q_B$, and the interval is $[-min(D, q_B), min(D, q_A)]$ in the small-switch regime. The models never fail together. The only limit on the gain is the size of the switch set and the error rate of the model that takes over.

In general, the width of the interval is $\Delta_{hi} - \Delta_{lo}$. In the small-switch regime, the width is $min(D, a) + min(D, b)$. The shared mass reduces $a$ and $b$, so it can shrink the interval. A narrow interval is not automatically good. If the interval shrinks around zero, the data certify that the rule does not help. Certification depends on the side of the threshold, not on the width alone.

The shared-error mass is a descriptive quantity, not a causal mechanism and not a universal law. It explains why a large shared error mass caps the repairable mass. It does not say that every fusion fails. It says that when the shared mass is large, the data have less room to certify a gain.

### 3.4 The set of possible joint tables

The observed table is a projection of the eight-cell joint distribution. Many eight-cell joint distributions give the same $q_A$, $q_B$, $q_{AB}$, and $D$. We call this set the possible-table set. The gain is a function on this set. It is not constant. Its image is the interval in Theorem 1.

Figure 2 shows the idea on a real cell. The observed table is from CRC-VAL-7k, model pair physics-to-resnet18. The three possible joint tables in panel (a) use the same four observed numbers and give gains $+0.0536$, $0.0000$, and $-0.0366$. The realized gain of this cell is $0.0387$. A deployer who saw only the table would not know which joint table is true. Panel (b) shows the feasible set in the $(s_10, s_01)$ plane. The gain is a linear function; its projection is the interval. Panel (c) shows the 36 real cells, sorted by the lower endpoint.

![Figure 2](figures/fig2_identification_fibre.png)

**Figure 2.** The set of possible joint tables. (a) One observed table from CRC-VAL-7k, physics-to-resnet18: $q_A = 0.1021$, $q_B = 0.0641$, $q_{AB} = 0.0274$, $D = 0.0536$. Three possible joint tables give gains $+0.0536$, $0.0000$, and $-0.0366$. Their inside-C cells are $(0.0536,0,0)$, $(0.0268,0.0268,0)$, and $(0,0.0366,0.0170)$ in the order $(s_{10},s_{01},s_{11})$. (b) The feasible set in the $(s_10, s_01)$ plane; its projection is the interval. (c) The 36 real cells, sorted by lower endpoint; bars are identification intervals, dots are realized gains.

The interval is not a confidence interval. It does not shrink when we collect more unlabeled data. The counts $q_A$, $q_B$, $q_{AB}$, and $D$ are already treated as known. More unlabeled data can make the counts more precise, but it cannot change the set of full tables that agree with them. It is also not a sampling interval for the validation counts; it is conditional on them. The interval shrinks only when we add an identifying assumption or labels. This is the subject of Section 4.

### 3.5 Relation to the bound from switch-set size alone, and to diversity

A simple bound is $|\Delta| \le D$. It follows from $\Delta = s_10 - s_01$ and $s_10 + s_01 \le D$ and uses only the size of the switch set. It is valid, but it is not the narrowest possible. The identification interval is a subset of $[-D, D]$. In the 36 cells, it is strictly inside $[-D, D]$ in every cell. The median identification width is $0.0187$. The median width of $[-D, D]$ is $0.0935$. The gain comes from the pairwise table. A deployer who knows only $D$ does not have it.

Diversity statistics describe the full table. Disagreement, the Q-statistic, and kappa measure how often two classifiers differ or how their errors co-occur. These statistics are useful, but they do not name the gain of a fixed rule. Two full tables can have the same diversity score and different gains. A diversity score is a summary, not a decision rule. This is why we do not select a pair by diversity and then report its gain as if the gain were identified. The gain must be computed from the rule and the counts, and it must be reported as an interval.

## 4. Two Dimensions of Evidence

### 4.1 Measurement and assumption

The interval depends on what we know. We separate two dimensions. The measurement dimension records what is measured: no labels, a labeled validation table, a small audit sample, or full labels. The assumption dimension records constraints that are imposed on the target rather than measured from data. The two dimensions answer different questions, and they carry different verification costs.

The measurement dimension has four levels:

- **L0.** We know only the switch-set size $D$. No pairwise table, no labels.
- **L1.** We add the pairwise table $q_A$, $q_B$, $q_{AB}$ from the validation set.
- **L3.** We add a small set of labels on the switch set. We study $k = 25, 50, 100, 200$.
- **L4.** We label every case in the switch set.

The numbering skips L2 because L2 is the assumption level, not a measurement level.

The assumption dimension has its own levels. The one we study is **L2**, the non-harmfulness assumption $\Delta \ge 0$. It restricts the possible-table set to $\{P : \Delta(P) \ge 0\}$. It is not a new observation. The same validation table can refute it, and in our data it does so in 7 of 36 cells. We report L2 as an assumption-restricted interval, not as a higher rung of measured information.

### 4.2 Widths and coverage

Table 3 reports the median width at each level. The numbers come from the 36 directed model-pair cells in Section 6.

**Table 3.** The two dimensions of evidence. Widths are medians over 36 cells. L2 is an assumption on the target, not an observation; its median is over the 29 cells where the assumption is feasible. The L3 row is not an identification level: it is a nominal 95% finite-population interval for $\Delta$ built from $k$ labels drawn at random on $C$. The rule is discrete-aware: it forms a Clopper–Pearson bound on each of the two indicator arms of $z \in \{-1, 0, +1\}$ at level $\alpha/4$ on each of the four sides — two arms, two endpoints — so the four one-sided statements together cover $\Delta$ with probability at least $1 - \alpha$ (Section S3). The L3 width is the realized width of the reported procedure, averaged over 400 independent label draws in each cell and then taken as a median over cells. The interval is a point only when the budget reaches the change-set size, and there it is exact, because the population mean of $z$ is then known. Coverage is the fraction of draws in which the interval contains the realized gain, for the fixed finite cohort; it is coverage over repeated label draws without replacement from this cohort, not a guarantee for new patients or new hospitals. The last column counts the cells in which the mean L3 width is below the L2 width, out of the 29 cells where L2 is feasible. Widths are rounded to three significant figures.

| Level | What is added | Median width | Finite-population coverage | Note |
|---|---|---|---|---|
| L0 | $D$ only | 0.0935 | not applicable | narrowest given $D$ only |
| L1 | pairwise table | 0.0187 | not applicable | narrowest possible |
| L2 (assumption) | assumption $\Delta \ge 0$ | 0.0146 | not applicable | 29/36 feasible; 7 refuted |
| L3, 25 labels | 25 labels on $C$ | 0.0245 | 0.997 | 2.8% census points, exact; narrower than L2 in 7 of 29 |
| L3, 50 labels | 50 labels on $C$ | 0.0159 | 0.997 | 8.3%; 9 of 29 |
| L3, 100 labels | 100 labels on $C$ | 0.00996 | 0.998 | 19.4%; 21 of 29 |
| L3, 200 labels | 200 labels on $C$ | 0.00648 | 0.999 | 38.9%; 28 of 29 |
| L4 | all labels | **0** | **1.000** | exact |

At L0, the only observed number is $D$. The compatible gains fill the interval $[-D, D]$. The all-repair table puts every switch-set case in the cell where B repairs A. The all-damage table puts every case in the opposite cell. Both tables agree with $D$. The interval is the narrowest possible given $D$ alone. The median width is 0.0935.

At L1, the pairwise table enters. The identification interval from Theorem 1 replaces $[-D, D]$. The median width falls to 0.0187. In every one of the 36 cells, the identification interval is strictly inside $[-D, D]$. The pairwise table removes a large part of the coarse uncertainty.

At L2, we impose the assumption that the rule is not harmful. The interval becomes $[max(0, \Delta_{lo}), \Delta_{hi}]$. This is an assumption-restricted identification interval, not a new observation. The assumption is feasible in 29 cells and refuted in 7. In the refuted cells, $\Delta_{hi} < 0$: every compatible law says the rule hurts. The median width over the 29 feasible cells is 0.0146. The assumption is testable, and the same data can refute it. It is not a free prior.

At L3, we spend labels on the switch set. We draw $k$ cases at random, observe whether A and B are right on them, and build the discrete-aware interval for $\Delta$. The estimated width of the procedure, averaged over 400 label draws per cell and then taken as a median over cells, is 0.0245, 0.0159, 0.00996, and 0.00648. The mean width is 32.5, 21.6, 14.3, and 9.0 in units of 0.001. The realized coverage is 0.997, 0.997, 0.998, and 0.999 at the four budgets, above the 95% nominal level everywhere.

We do not obtain this coverage by raising the nominal level. A normal interval at the same 95% level, with the finite-population correction, covers only 0.939, 0.947, 0.939, and 0.930 on the draws where it produces an interval. On a three-valued, heavily imbalanced $z$ the normal approximation is too narrow, and its failure is visible: 20.0%, 18.3%, 23.9%, and 40.1% of its draws collapse to a single point. Those point draws are of two kinds. When $k$ reaches the size of the switch set every case is labelled and the point is exact: these census draws are 2.8%, 8.3%, 19.4%, and 38.9% of draws and they always cover. Below that point, when one model repairs the other on almost every switch-set case, a small sample often returns the same $z$ on every case, the sample variance vanishes, and the interval collapses at a value that is not the population mean; those draws are 17.2%, 10.0%, 4.5%, and 1.2% of draws and cover none of them. A rule that depends on the sample variance cannot see this. The discrete-aware rule can, because it works with the count of $+1$ and $-1$ cases rather than with their variance, and it does not collapse when a small sample happens to be constant.

A bootstrap half-width does not help, because a resampled interval built from a constant sample is still a point; the five rules compared in Section S3 (normal at 95% and at 99%, bootstrap, the variance-stabilised form, and the discrete rule) separate exactly along this line. The discrete rule is wider than the 99% normal form we would otherwise have to pre-register, and it buys a certificate that holds at 95% at every budget; Section S3 reports both mean widths.

L3 does not always beat L2. With the realized widths, the L3 interval is narrower than the L2 interval in 7 of the 29 feasible cells at 25 labels, in 9 of 29 at 50 labels, in 21 at 100, and in 28 at 200. Against the L1 identification interval it is narrower in 20, 24, 33, and 35 of the 36 cells. Small label budgets can therefore be worse than the structural interval, because a conservative sampling interval can exceed the width that the pairwise table already identifies. The crossover is a budget question rather than a rule question: the median L3 width is 2.08 times the L2 width at 25 labels, 1.16 at 50, 0.70 at 100, and 0.44 at 200, so the structural bound is matched between 50 and 100 labels. The same data also bound how narrow any such interval can be. For a cell with m switch-set cases and a budget of k labels, a one-sided population puts all of the change on B's side, so the gain is $D u / m$ for u repaired cases, and a sample of k labels follows a hypergeometric law. A procedure that keeps coverage at least $1-\alpha$ for every admissible u is then a linear program: pick an interval for each possible sample count so that every population on a grid of u is covered, and minimise the worst-case expected width. Solving it per cell on a fifty-point grid gives a mean lower bound of 0.0181, 0.0127, and 0.0084 at 25, 50, and 100 labels. The discrete-aware rule is 1.6, 1.5, and 1.5 times wider. Refining the grid raises the bound by roughly a tenth, so it is a sequence that tightens with the grid and has not reached its limit; what it does settle is that the realized width is within a factor of two of any procedure that holds coverage on the same populations. The two-point construction used earlier could not show this, because it is first order and came out an order of magnitude below the rule. The normal-theory budget, evaluated with each cell's own variance, has a median of 39.0 labels over the 29 feasible cells; it is arithmetic and not a bound, and nothing here rules out a procedure that reaches the target width with fewer labels.

The largest-gap sample shows the limit of what a sample can certify. Its bias sits in the estimate, not in the width. In the case-level comparison of Section 5.4, labelling the cases with the largest confidence gap gives coverage 0.273 at 25 labels and 0.303 at 100 labels under the normal rule, against 0.756 and 0.900 for uniform sampling in the same experiment: the interval is centred on a selected sample mean, so the nominal coverage no longer refers to the cell. A narrow interval from a selected sample is not a valid interval, and no width accounting repairs it, because the estimand itself has moved.

![Figure 3](figures/fig3_information_ladder.png)

**Figure 3.** The two dimensions of evidence. (a) Interval width by level: L0 uses $D$; L1 adds the pairwise table; L2 imposes $\Delta \ge 0$ (29/36 cells); L3 adds 25–200 labels; L4 uses all labels. (b) Realized coverage of the nominal 95% discrete-aware intervals, whose only point draws are exact census draws.

### 4.3 What the dimensions do not say

A narrow interval is not automatically a more accurate one: if its coverage is low, it can be narrow and wrong. The L3 intervals are narrower than the L2 intervals in 7 of 29 cells at 25 labels, in 9 of 29 at 50, in 21 of 29 at 100, and in 28 of 29 at 200; their realized coverage is 0.997 to 0.999. The L2 interval is an identification statement under an assumption. The L3 interval is a sampling statement under a random-sample design. They answer different questions.

The dimensions do not rank assumptions as bad. An assumption can be useful when it is stated, tested, and reported. The L2 assumption is refuted in 7 of 36 cells. A paper that hides the refuted cells would report a narrower interval than the data support. The dimensions make the refutation visible.

Neither dimension dominates the other. Each shrinks the interval for its own reason, and each costs something different to obtain.

### 4.4 What happens as the budget grows

The interval in (14) is a finite-sample construction, and the paper's claims do not
need asymptotics. A theory reader will still ask what the construction converges to,
because that is what separates a rule of thumb from an estimator. This subsection
answers the question for the sampling scheme actually used: $k$ labels drawn without
replacement from a fixed cell of $m$ cases, with $k/m \to \rho \in [0,1)$.

**Sampling model.** Let $z_i \in \{-1,0,+1\}$ be the gain the rule earns on case $i$
inside the switch set, so that $\Delta = D \mathbb{E}[z]$ with $D = m/n$ fixed.
Write $p_+ = \mathbb{P}(z=1)$, $p_- = \mathbb{P}(z=-1)$, $p_0 = 1 - p_+ - p_-$,
$\sigma^2 = p_+ + p_- - (p_+ - p_-)^2 = \mathrm{Var}(z)$, and
$s_\pm^2 = p_\pm (1 - p_\pm)$. The three quantities differ: $s_\pm$ is the binomial
standard deviation of one arm, while $\sigma$ is the standard deviation of the
signed sum, which carries the negative covariance between the two arms.

**Theorem 2 (design-based limit).** If $k \to \infty$ with $k/m \to \rho < 1$, then
$k^{1/2}(\hat{\Delta} - \Delta) \Rightarrow N\{0, D^2 \sigma^2 (1-\rho)\}$, where
$\hat{\Delta} = D \bar z$. Consequently the normal interval with a finite-population
correction has limiting width $2 z_{1-\alpha/2} D \sigma (1-\rho)^{1/2} k^{-1/2}$ and
limiting coverage $1-\alpha$.

*Proof sketch.* Sample means of a without-replacement sample satisfy a central limit
theorem with variance $\sigma^2 (1-\rho)/k$ once the sampling fraction tends to
$\rho$; the finite-population correction is exactly the factor $(1-\rho)$ inside the
variance, and the delta method carries it through $D$. The width statement follows by
substituting the consistent variance estimate $\hat\sigma^2$.

**Theorem 3 (what the four-tail interval converges to).** Under the same limit, the
interval (14) has $\sqrt{k}\, w_k \to 2 z_{1-\alpha/4} D (s_+ + s_-)$, where $w_k$ is
its width, and its coverage tends to one. Two features drive the gap to Theorem 2.
First, the four single-sided budgets cost the factor $z_{1-\alpha/4}/z_{1-\alpha/2}$
on each arm. Second, the interval treats the two arms as independent binomials, so it
pays the sum of the arm deviations $s_+ + s_-$ rather than the deviation of the signed
sum $\sigma$, and $s_+ + s_- \geq \sigma$ with equality only in the degenerate case
$p_+ = p_- = 0$. Because (14) applies no finite-population correction, its limiting
width does not depend on $\rho$ at all.

**Corollary (efficiency loss, in closed form).** Write the ratio of the limiting
widths as $c(p,\rho) = \dfrac{z_{1-\alpha/4}}{z_{1-\alpha/2}} \cdot
\dfrac{s_+ + s_-}{\sigma} \cdot (1-\rho)^{-1/2}$. Then $c \geq
\dfrac{z_{1-\alpha/4}}{z_{1-\alpha/2}} (1-\rho)^{-1/2} = 1.1436\,(1-\rho)^{-1/2}$ at
$\alpha = 0.05$, and $c \to \infty$ as $\rho \to 1$: sampling a vanishing fraction of
the cell costs nothing, sampling most of it costs everything the interval could have
gained. At the sampling fractions this paper uses, $k/m \le 25/625 = 0.04$, the last
factor is at most $1.02$ and the gap is dominated by the first two.

**Numerical check.** Table 6 reports a known-truth simulation on synthetic cells with
$D = 0.25$, $4{,}000$ replications per budget, and budgets from $k = 100$ to
$k = 1{,}600$. Coverage of (14) is at least 0.9998 at every budget, as Theorem 3 predicts,
while the normal interval sits at its nominal level. The measured ratio of
widths approaches the predicted $c$ as $k$ grows, and the
last row shows the same mechanism at a different variance profile.

| budget $k$ | $(p_-, p_+)$ | coverage (14) | coverage, nominal | ratio to Theorem 2 width | predicted $c$ |
|---|---|---|---|---|---|
| 100 | (0.30, 0.10) | 1.0000 | 0.9493 | 1.92 | 2.04 |
| 400 | (0.30, 0.10) | 1.0000 | 0.9503 | 2.02 | 2.04 |
| 1,600 | (0.30, 0.10) | 1.0000 | 0.9473 | 2.06 | 2.04 |
| 1,600 | (0.10, 0.10) | 1.0000 | 0.9527 | 2.22 | 2.17 |

Table 6. Known-truth simulation for the design-based interval. The ratio column
compares the mean width of (14) with the width implied by Theorem 2 at the same
budget; the last column is $c(p,\rho)$ evaluated at the simulated parameters. The
coverage columns are for $\Delta$, not for $\theta$.
Two readings follow. The interval is asymptotically conservative rather than
asymptotically tight, so the empirical gaps reported in Section 6 are not artefacts of
a small sample; and the factor costs are attributable, which matters if a user wants
to trade some of them away. Dropping the finite-population correction is the cheapest
choice at small $\rho$ and the most expensive at large $\rho$; recovering the
covariance term would require a joint interval for the two arms rather than two
single-arm intervals combined by Bonferroni. We do not pursue either here, because the
paper's use case draws a few dozen labels from cells of several hundred cases, and
because the identification result of Section 3 is what the rule needs, not efficiency.

## 5. Certification-First Routing

### 5.1 The decision rule

The interval is useful only if it changes a decision. Fix a threshold $\tau$. The threshold is the smallest gain that makes the rule worth deploying. It is a policy choice, not a statistical parameter. It encodes the cost of a wrong deployment and the value of a correct one.

The certification-first rule has three actions:

- **Deploy** if $\Delta_{lo} \ge \tau$. Every compatible law gives a gain at or above the threshold.
- **Reject** if $\Delta_{hi} < \tau$. Every compatible law gives a gain below the threshold.
- **Audit** if $\Delta_{lo} < \tau \le \Delta_{hi}$. The compatible laws fall on both sides of the threshold.

We call a decision certified when every full table consistent with the counts gives the same side of the threshold. This is a statement about the counts, not a confidence statement, and it is not a guarantee of clinical benefit. Each threshold is a separate statement about one cell: the five rows of Table 4 are five such statements, and no statement in this paper is simultaneous over the 36 cells. A deployer who acts on all 36 at once needs a multiple-comparison correction that we do not supply. In other words, the counts leave no room for the opposite decision.

An audit collects labels on selected cases. It names the missing observation and a candidate labeling design. The label cost we report is empirical; we do not give a general formula for a budget that guarantees resolution. The deployer can spend labels on the switch set, or lower the threshold, or abandon the pair. The choice stays explicit.

### 5.2 Zero-new-label decisions

We first apply the rule with the validation table and no new labels. The input is the pairwise table and the switch-set size. Table 4 reports the decisions at five thresholds.

**Table 4.** Zero-new-label decisions on the 36 directed model-pair cells. The intervals are the identification intervals from Theorem 1. The mean $\Delta$ is the realized gain of the deployed cells.

| $\tau$ | Deploy | Reject | Audit | Mean $\Delta$ of deployed |
|---|---|---|---|---|
| 0.00 | 13 | 7 | 16 | 0.0969 |
| 0.01 | 12 | 16 | 8 | 0.1046 |
| 0.02 | 12 | 18 | 6 | 0.1046 |
| 0.05 | 11 | 19 | 6 | 0.1097 |
| 0.10 | 4 | 29 | 3 | **0.1500** |

At $\tau = 0$, 13 cells deploy, 7 reject, and 16 audit. The 13 deployments are the pairs where the lower endpoint is above zero. The 7 rejections are the pairs where the upper endpoint is below zero: the rule is certified harmful relative to the base model. The 16 audits are the pairs where zero is inside the interval. The sign is not identified by the pairwise table.

The 13 deployments are not spread across pairs. They are the pairs where the second model is much better than the first and the shared error mass is small. The 12 deployments at $\tau = 0.02$ are the physics-to-ctranspath and physics-to-phikon pairs, and the resnet18-to-ctranspath and resnet18-to-phikon pairs, in each of the three evaluation settings. Because two of the three settings are the same CRC-VAL-HE-7K images rendered at different resolutions (Section 6.1), these 12 cells carry the information of 4 pairs in 2 image collections. The rule is certified helpful when the second model is a strong encoder and the first model is a weaker reference.

The two renderings of CRC-VAL-HE-7K do not give identical decisions. At $\tau = 0$ the native-resolution setting deploys 5, rejects 3, and audits 4 of its 12 cells, while the PathMNIST setting deploys 4, rejects 2, and audits 6. At $\tau = 0.10$ the native-resolution setting deploys none of its 12 cells and the PathMNIST setting deploys 2. The decisions agree in direction but not cell by cell, so the second rendering is a robustness check, not an independent replication.

As $\tau$ rises, fewer cells deploy and the mean gain of the deployed set rises. At $\tau = 0.10$, only 4 cells deploy, with a mean gain of 0.1500. This is a precision-coverage trade-off. A high threshold buys a higher average gain by rejecting or auditing more pairs. A low threshold deploys more pairs, but some of them have small gains.

The 7 rejections at $\tau = 0$ deserve attention. They are cells where the rule is certified harmful. In each case, the second model is worse than the first on the switch set, and the interval is entirely below zero. This is a statement about the rule, not about the model: switching on these cases loses more than it gains.

### 5.3 Finite-label audits

An audit can be resolved with labels. We draw $k$ cases at random from the switch set, observe whether each model is right, and build the discrete-aware interval for $\Delta$ on the two indicator arms, at 95% nominal level. At $k = 25$, 50, 100, and 200, the mean width is 32.5, 21.6, 14.3, and 9.0 in units of 0.001.

The realized coverage is 0.997, 0.997, 0.998, and 0.999. The only point intervals are census draws, where every case in the change set is labelled and the point is exact, so no draw carries a certificate that can be wrong. The price of the guarantee is width: the mean width is 32.5 in units of 0.001 at 25 labels and 9.0 at 200, and it falls monotonically with the budget.

The audit rate at $\tau = 0.02$ falls from 0.127 at 25 labels to 0.091 at 50, 0.054 at 100, and 0.029 at 200. False certification is 0.000000 at every budget. More labels resolve audits, as expected. The width and the audit rate fall together. The cost is the label budget.

The policy is conservative at $\tau = 0$. The false-deploy rate is 0.000069 at 25 labels and the false-reject rate is 0.000694 at 50 labels. At $\tau = 0.05$, the false-deploy rate is 0.000208 at 25 labels. In these 36 cells, a higher threshold makes a false deploy slightly more likely, because the interval must clear a higher bar. This is an observed pattern in this grid, not a monotonicity theorem: the false-deploy rate depends on the joint distribution of the interval and the realized gain, and that distribution can change with the population. The deployer who chooses a high threshold should also choose a larger label budget, or accept a higher audit rate.

At $\tau = 0$ the audit rate is 0.210 at 25 labels, falling to 0.146, 0.081, and 0.080 at the larger budgets, while coverage stays at 0.997 or above. The rule therefore does not trade coverage for resolution: it is the width, not the coverage, that the budget buys. We do not offer a general formula for the required budget $k^*(\tau, \alpha, \text{cell})$. The cost depends on the cell, the threshold, and the distribution of the switch-set outcomes. The experiment reports candidate designs and their empirical cost, not a universal budget law.

### 5.4 Selection: which pair, and which cases

Two different selections are often confused. A deployer may pick the model pair out of many candidates, and a sampler may pick the cases to label. Theorem 1 is a statement about a fixed pair and a fixed, label-free switch set, so neither selection is inside its scope. We study them in two separate experiments. Panel A selects the pair and uses the paper's discrete-aware rule. Panel B selects the cases and holds the interval rule at the naive normal form, so that the four sampling designs can be compared like for like. The arms of the two panels condition on different cells and use different interval rules, so their coverages are not comparable with each other, and neither is comparable with the fixed-pair numbers of Section 4.2.

**Table 5, panel A.** Selecting the pair under the discrete-aware rule. The candidate pool is 33 ordered pairs (9 in CRC-VAL-HE-7K, 12 in NCT-CRC-9k, 12 in PathMNIST). Each of the three settings contributes 400 draws, so each arm is evaluated on 1200 decisions. Coverage is the realized coverage of the nominal 95% interval for the pair that the arm selects in that draw; label cost is the expected number of labels spent per decision, counting the labels used for selection. The pre-registered arm fixes the pair from the zero-label validation table and spends labels only on the audit. The last row does not select a pair: it samples cases within the pre-registered pair, and it is included so that the case-selection design of Section 5.4 can also be read under the exact rule.

| Arm | Coverage at 25 | Coverage at 100 | Labels per decision at 25 | Labels per decision at 100 | Median width at 25 |
|---|---|---|---|---|---|
| Pre-registered pair | 1.000 | 0.997 | 25.0 | 100.0 | 0.0544 |
| Same labels for selection and certification | 1.000 | 1.000 | 275.0 | 1053.7 | 0.0449 |
| Independent labels for certification | 0.999 | 0.999 | 300.0 | 1153.7 | 0.0544 |
| Largest confidence gap (case-level, fixed pair) | 1.000 | 1.000 | 25.0 | 100.0 | 0.0449 |

**Table 5, panel B.** Selecting the cases under the naive normal rule. The experiment uses the same 33 cells, a fixed pair per cell, and 200 draws per cell. Coverage is the realized coverage of a nominal 95% normal interval. Widths are means over draws. Panel B holds the interval shape fixed on purpose: it asks what the sampling design alone does.

| Arm | Coverage at 25 | Width at 25 | Coverage at 100 | Width at 100 |
|---|---|---|---|---|
| Uniform | 0.756 | 0.0202 | 0.900 | 0.0097 |
| Stratified allocation | **0.762** | 0.0200 | **0.903** | 0.0096 |
| Adaptive two-phase sampling | 0.630 | 0.0235 | 0.808 | 0.0122 |
| Largest confidence gap | 0.273 | 0.0125 | 0.303 | 0.0052 |

**Panel A: selecting the pair.** Suppose a deployer has several candidate pairs and wants to pick the best one. If the same labels are used to pick the pair and to certify it, the fixed-pair guarantee no longer applies to the selected pair. The selection makes the observed gain look good, and the same labels cannot also certify it. A selection-safe procedure separates the two steps: it pre-registers the pair before any labels are drawn, or it splits the labels into a selection part and an independent certification part.

Across the 33 candidate pairs, pair selection turns out to be a mild risk, and this is worth stating plainly because it contradicts the usual expectation. The ordering below is exploratory rather than pre-registered: we looked at the cells first and then named the rule that picks the pair. The pre-registered pair is physics-to-phikon in all three settings: its identification lower endpoint is the largest of the candidates, its realized gains are 0.0857, 0.1803, and 0.1338 with lower endpoints 0.0818, 0.1661, and 0.1178, and it is also the pair with the largest realized gain. The selected pair is the truly best pair in 93.7% of draws at 25 labels, 97.7% at 50, and 99.4% at 100. The mean optimistic bias of the selected pair's estimated gain is 0.000923 at 25 labels, 0.000202 at 50, and 0.000254 at 100. The pair ranking in this data is stable, because one pair wins by a wide margin; a winner's-curse argument that assumes near-ties would overstate the danger here.

Under the discrete-aware rule all four arms reach the nominal level: 1.000, 1.000, 0.999, and 1.000 at 25 labels, and 0.997 to 1.000 at 100. What selection costs here is not coverage but labels: pre-registration spends 25.0 labels per decision at 25 labels, while using the same labels for selection and certification spends 275.0 and independent certification spends 300.0 labels per decision, because every candidate pair must be labelled before it can be ranked. The median width is 0.0544 at 25 labels and 0.0167 at 100 for the pre-registered arm. Pair selection is therefore a budget question in this data, not a validity question.

**Panel B: selecting the cases.** Panel B keeps the naive normal rule and varies only the sampling design. Sampling at random covers 0.756 at 25 labels and 0.900 at 100. Allocating the sample across confidence-gap strata without using labels is statistically indistinguishable from random sampling at this sample size: 0.762 and 0.903, differences of 0.006 and 0.003, well inside the 0.025 minimum detectable difference of the panel. This is a legitimate design, because the strata are defined by the two models' confidence scores and not by labels.

Adaptive two-phase sampling is different and is not independent certification. The first half of the budget is drawn at random from both strata, the stratum with the better estimated gain is chosen, and the remaining budget is drawn from that stratum; both stages are then pooled into one estimate and one interval. The estimate therefore uses the labels that chose the stratum. Its coverage is 0.630 at 25 labels and 0.808 at 100, below the random-sample arm at the same budget. We report this as an allocation design with a coverage cost, not as a selection-safe procedure.

Sampling the largest confidence gaps is a boundary case rather than a design. Its width is the narrowest of the four arms, 0.0125 at 25 labels and 0.0052 at 100, and its coverage is 0.273 and 0.303. The interval is narrow because the sample is not representative, and the realized gain falls outside it in about three quarters of draws. A narrow interval from a selected sample is not a valid interval.

The comparison between the two panels is the point of the experiment. Under a rule that assumes a variance, non-random sampling breaks coverage: the largest-gap arm falls to 0.273. Under the discrete-aware rule the same arm covers 1.000 in panel A, because its interval is built from counts and is wide enough to absorb the selection. That is an empirical observation about these cells, not a theorem: a confidence interval computed on a non-random sample is still not a design-based interval. Splitting the budget does not by itself repair the bias, because the second sample is drawn from the same selected region. What repairs it is drawing the certification sample from the cell with known selection probabilities, or weighting the selected sample by the inverse of its selection probability. Neither is implemented here, so the largest-gap arm stays a boundary case rather than a design. The guarantee that survives selection is the audit itself, which spends labels until the interval is narrow enough to decide. The two panels therefore answer different questions, and their levels should not be compared.

<!-- pagebreak -->

### 5.5 Three decisions

Table 6 shows three cells from CRC-VAL-7k at $\tau = 0.02$. They are the three actions.

**Table 6.** Three real cells from CRC-VAL-7k at $\tau = 0.02$. The interval is the identification interval. The action follows the rule in Section 5.1. Here ctrans is short for ctranspath.

| Pair | $D$ | $\Delta_{lo}$ | $\Delta_{hi}$ | $\Delta$ | Action |
|---|---|---|---|---|---|
| physics→phikon | 0.0870 | 0.0818 | 0.0870 | 0.0857 | deploy |
| physics→resnet18 | 0.0536 | −0.0366 | 0.0536 | 0.0387 | audit |
| ctrans→physics | 0.0234 | −0.0234 | −0.0103 | −0.0160 | reject |

The deploy cell is physics-to-phikon. The rule switches 0.0870 of cases. The interval is $[0.0818, 0.0870]$. The realized gain is 0.0857. At $\tau = 0.02$, the whole interval is above the threshold. The lower endpoint is 0.0818 in error-rate units. This is a strong, certified gain. The interval is narrow because phikon's error rate is low and its errors overlap little with physics.

Take the cell studied in Section 6.3. At $\tau = 0$ it deploys, and at $\tau = 0.02$ its interval crosses the threshold. The table does not decide the case: the rule may help or hurt. An audit can spend labels on the switch set and narrow the sampling interval, but the structural interval remains, so the decision stays open until those labels are collected.

The reject cell is ctranspath-to-physics. The interval is $[-0.0234, -0.0103]$. The realized gain is −0.0160. At $\tau = 0.02$, the whole interval is below the threshold. The rule would replace a low-error model with a high-error model on the switch set. The data certify the loss.

![Figure 4](figures/fig4_certification_routing.png)

**Figure 4.** Certification-first routing. (a) Three real cells from CRC-VAL-7k at $\tau = 0.02$. Bars are identification intervals; dots are realized gains. The deploy cell has the whole interval above $\tau$; the audit cell crosses $\tau$; the reject cell is below $\tau$. (b) Labels on the switch set. Mean interval width (left) and audit rate at $\tau = 0.02$ (right) fall as the label budget grows.

### 5.6 Exact, simultaneous and design-weighted versions

Three variants of the interval are worth separating. They answer different questions and cost different amounts.

**Exact under the design.** The bound in Section 5.3 inverts a binomial tail, which treats a without-replacement draw as if it were with replacement. Inverting the hypergeometric tail instead gives an interval that is exact under the sampling design. Its two-sided coverage at the four budgets is 0.9947, 0.9950, 0.9938 and 0.9949, and its mean width is 0.0315, 0.0201, 0.0125 and 0.0073, against 0.0325, 0.0216, 0.0143 and 0.0090 for the binomial form. The binomial interval is therefore conservative rather than wrong, and the exact one is narrower at every budget. We keep the binomial form as the reported rule because every earlier table was computed with it, and report the exact version here so that the cost of that choice is visible.

**Simultaneous over cells.** The 36 cells are 36 statements. If a deployer acts on all of them at once, the error budget has to be split across cells: $0.05/36$ per cell, still with four tails, gives a per-tail budget of 0.000347222. At $\tau = 0$ the action shares then move from 0.520, 0.368 and 0.113 for deploy, reject and audit, when each cell carries its own $\alpha$, to 0.503, 0.337 and 0.160. The correction costs about five points of audits. No statement in this paper is simultaneous in that sense.

**Design-weighted selection.** The largest-gap arm of Table 5 cannot be repaired by splitting the budget, because the bias is in the point estimate. It can be repaired by design, and the repair can be measured on the same cells. Drawing cases without replacement with probabilities proportional to the confidence gap and keeping the inclusion probabilities removes the bias: the Hájek [29] form moves it from +0.0122, +0.0109 and +0.0096 to -0.0009, -0.0003 and -0.0012 at 25, 50 and 100 labels. Coverage does not follow, because a systematic probability-proportional-to-size draw with one random start has no computable joint inclusion probabilities, and the Poisson linearisation that stands in for them is anti-conservative: coverage is 0.253, 0.254 and 0.209. Resampling that same sample does not repair it either (0.274, 0.286 and 0.281).

What does recover coverage is a design that admits a variance estimator, together with an interval that cannot collapse on a ternary outcome. Drawing one case from each of $k$ gap-ordered strata admits the Hartley–Rao paired estimator [28]; with it coverage reaches 0.715, 0.809 and 0.885. The residual failure is structural rather than arithmetic: because $z \in \{-1, 0, +1\}$, the two paired draws often return the same value, the variance estimate is exactly zero in 21.5, 11.1 and 17.2 percent of draws, and a zero-width interval cannot cover. Replacing the estimate by the distribution-free bound $\mathrm{Var}(z) \le 1$ — the right bound for a ternary $z$, not the quarter that belongs to a $0/1$ indicator — gives 0.990, 0.984 and 0.991, at widths 4.0, 4.1 and 4.4 times those of the deterministic arm. That arm is narrow because it is not a sample: it covers 0.273, 0.303 and 0.303. The selection bias is therefore removable by design, a valid interval for that design is available at a factor of about four in width, and the cheap alternative is not a cheaper version of the same guarantee but a different, uncovered statement.

## 6. A Real Medical Case

### 6.1 Data and models

We use two public tissue collections, evaluated under three settings. NCT-CRC-9k has 9,000 colorectal cancer histology patches. CRC-VAL-HE-7K has 7,180 patches held out from the NCT-CRC training collection. The PathMNIST-7k test set is a 28-pixel rendering of CRC-VAL-HE-7K, as documented in the MedMNIST v2 description of its splits [25]: both have 7,180 cases, the nine-class histograms are identical class by class (1338, 847, 339, 634, 1035, 592, 741, 421, 1233), and the sorted label vectors are equal, although the row order differs. We therefore treat PathMNIST as a second view of the same images rather than as an independent cohort, and we count two independent collections, not three. The three settings remain separate cells because the features are re-extracted at a different resolution. All collections are public benchmarks. They are not clinical deployment data, and they contain no patient records.

We use four fixed feature sets: a 110-dimensional handcrafted reference (physics), ResNet18 features, CTransPath features, and Phikon features. For each setting, a RandomForest (500 trees, seed 42) produces one prediction and one confidence per case. The confidence is the maximum predicted class probability. No deep network is trained or fine-tuned for this paper, and no network is trained for the physics features. We build these caches from public checkpoints. Their versions and preprocessing are part of the project record, and we do not re-derive them here.

The prediction protocol deserves a precise statement, because it is not the usual out-of-fold protocol. Cases are split into five stratified folds. For each fold $f$, a forest is trained on the cases of fold $f$ alone and used to predict the complementary four folds, and later iterations overwrite earlier predictions. Every case is therefore predicted by a forest that never saw its label, but also by a forest trained on one fifth of the data: in this implementation the 80% of cases in folds 0–3 are scored by the forest trained on fold 4, and the 20% in fold 4 by the forest trained on fold 3. Each forest is trained on 1,436 cases in the two 7,180-case settings and 1,800 in the 9,000-case setting. The usual protocol, which scores a case with a forest trained on the other four folds, gives different predictions on 5–9% of cases and higher accuracy: 0.931 versus 0.898 on CRC-VAL-HE-7K, 0.833 versus 0.787 on NCT-CRC-9k, and 0.875 versus 0.832 on PathMNIST, a gap of 3.3 to 4.6 points. The interval analysis is conditional on the predictions that were used, so we report the protocol and the gap rather than a single accuracy figure. The switch set is defined by disagreement and confidence: a case enters $C$ when the two predictions differ and the second model has higher confidence than the first. We require at least 20 switch-set cases. Each setting contributes 12 ordered pairs, for 36 cells in total, of which 33 have at least 40 switch-set cases.

This design answers a narrow question. Given two fixed models and a fixed routing rule, what can the observed table certify? It does not answer how to train a better router. It does not estimate the effect of fusion on patient outcomes. It tests the logic of certification on real error patterns.

### 6.2 Cohort-level results

The identification interval is strictly inside $[-D, D]$ in all 36 cells. The median widths are the ones reported in Section 3.5. The pairwise table always adds information beyond the size of the switch set.

The median switch-set size $D$ is 0.0468. The median error rates are $q_A = q_B = 0.0445$. The median shared error rate is $q_{AB} = 0.0094$. The median exclusive mass is 0.0269. The median width is 0.0187, the minimum is 0.0039, and the maximum is 0.173. The widest intervals come from large switch sets in which the two models exchange errors in both directions. The narrowest come from small switch sets, or from a strong asymmetry between the two models that drives one of the two repair masses close to zero.

The shared-error mass is large. The median share $q_{AB} / q_A$ is 0.455. The maximum is 0.808, and the minimum is 0.019. In the median cell, 0.455 of A's errors are also B's errors. In the most shared cell, 80.8% of A's errors are shared. This is the empirical reason the exclusive mass is limited. It is also the reason a promise of complementarity is not enough: a large part of the error mass may be common. This is an operational statement about $q_{AB}$. It is not evidence that the errors come from one image artifact, one label error, or one biological cause; the benchmark does not measure those mechanisms.

At $\tau = 0$, 13 cells deploy, 7 reject, and 16 audit. At $\tau = 0.02$, 12 deploy, 18 reject, and 6 audit. The 13 deployments at $\tau = 0$ are the pairs where the lower endpoint is above zero. The 7 rejections are the pairs where the upper endpoint is below zero. The 16 audits are the pairs where zero is inside the interval.

These counts are stable to about one decision. We resampled the cases of each cohort with replacement 1000 times, recomputed the four counts, the two endpoints, and the action. The expected number of the 36 decisions that flip is 0.878 at $\tau = 0$ and 0.001 at $\tau = 0.02$. Six cells keep an action whose margin to the threshold is smaller than three case-level standard errors, and two are smaller than one. The two fragile cells are the smallest switch sets in the study. ctranspath-to-phikon on CRC-VAL-HE-7K has $m = 35$, its lower endpoint is 0.000139 above zero, and the action flips to audit in 0.445 of redraws. phikon-to-resnet18 on the same collection, also $m = 35$, rejects with an upper endpoint 0.000557 below zero and flips in 0.305 of redraws. Both are reported as they stand; at $\tau = 0.02$ neither is fragile.

The 12 deployments at $\tau = 0.02$ follow a pattern. They are the physics-to-ctranspath and physics-to-phikon pairs, and the resnet18-to-ctranspath and resnet18-to-phikon pairs, in each of the three settings. The pattern is not a universal law. It says that in these data, a strong encoder replacing a weaker reference has a certified gain. The reverse pairs are rejected or audited.

The 7 refuted cells at L2 are the cells where the assumption $\Delta \ge 0$ is false. They are not a small rounding error. They are 7 of the 36 cells. A paper that assumed a nonnegative gain without testing it would report a narrower interval than the data support.

### 6.3 Three actions

Table 6 and Figure 4a show the three actions on three cells from CRC-VAL-7k. The deploy cell is physics-to-phikon. The rule switches 0.0870 of cases, and the interval is $[0.0818, 0.0870]$. The realized gain is 0.0857. The lower endpoint is 0.0818 in error-rate units. At $\tau = 0.02$, the whole interval is above the threshold.

The audit cell is physics-to-resnet18. The interval is $[-0.0366, 0.0536]$, and the realized gain is 0.0387. The interval crosses the threshold, so the pairwise table does not decide the case: the rule may help or hurt. The decision stays open until labels are collected.

The reject cell is ctranspath-to-physics. The interval is $[-0.0234, -0.0103]$, and the realized gain is −0.0160. The rule would replace a low-error model with a high-error model on the switch set. The data certify the loss.

The three cells are not selected to be representative. They are the three actions. The full distribution is in Figure 2c. The same procedure produces all three actions, and the action follows from the interval and the threshold.

### 6.4 Diversity is not a decision rule

A diversity score is a summary of the full table. Disagreement, the Q-statistic, and kappa measure how often two classifiers differ or how their errors co-occur. These scores can be useful for describing a pair. They do not identify the gain of a fixed rule. Two full tables can have the same diversity score and different gains.

The interval uses the counts $q_A$, $q_B$, $q_{AB}$, and $D$. It does not use a diversity score. A pair can be diverse and still have a small exclusive mass. A pair can be less diverse and still have a certifiable gain. We do not rank pairs by diversity and then report the top pair as if its gain were identified. We compute the interval for each pair and apply the threshold.

### 6.5 The confidence scale

The switch set uses the comparison $conf_B > conf_A$. Raw confidence scores from different models are not on a common scale. A model that is systematically overconfident can enter the switch set more often. The interval is conditional on the switch set, so the definition of $C$ matters. We check two alternatives to the raw rule. The percentile rule compares each model's confidence with its own within-cohort rank: a case enters $C$ when the predictions differ and B's percentile is above A's. The disagreement rule drops confidence entirely: every disagreement enters $C$. Table 7 reports the results.

**Table 7.** Sensitivity to the definition of the switch set. Each row recomputes the 36 cells from the sealed predictions with a different $C$. The action counts are at $\tau=0$ and $\tau=0.02$. The last two columns count the cell-action pairs that differ from the raw rule separately at each threshold, and then pooled over the two thresholds.

| Switch set $C$ | Actions at $\tau=0$ (deploy / reject / audit) | Actions at $\tau=0.02$ (deploy / reject / audit) | Median width | Median $\Delta$ | Changed at $\tau=0$ | Changed at $\tau=0.02$ | Pooled |
|---|---|---|---|---|---|---|---|
| Raw confidence | 13 / 7 / 16 | 12 / 18 / 6 | 0.0187352 | 0.0045265 | — | — | — |
| Within-model percentile | 12 / 12 / 12 | 12 / 18 / 6 | 0.0186812 | 0.0052228 | 6 of 36 | 0 of 36 | 6 of 72 |
| Disagreement only | 17 / 17 / 2 | 14 / 21 / 1 | 0.0115556 | 0.0 | 14 of 36 | 5 of 36 | 19 of 72 |

At the operating threshold $\tau = 0.02$, the raw and percentile rules agree on all 36 actions: 12 deploy, 18 reject, and 6 audit. At $\tau = 0$, six of the 36 actions differ under percentile normalization, so the pooled count is 6 of 72 and every change sits at the lower threshold. Dropping confidence is a larger change: 14 of 36 actions differ at $\tau = 0$ and 5 of 36 at $\tau = 0.02$, 19 of 72 pooled. The interval is conditional on $C$. A deployer should pre-register the switch-set rule and report the confidence definition. A calibration study would make the raw comparison more defensible; we do not have one here.

### 6.6 What the case study shows

The case study shows the procedure in action. It certifies 13 gains, rejects 7 losses, and sends 16 cells to audit at $\tau = 0$. It certifies 12 gains at $\tau = 0.02$. It shows that the shared-error mass is large in these models. It shows that a small label budget costs width rather than coverage: at 25 labels the mean interval width is 32.5 in units of 0.001, the coverage is 0.997, and the audit rate at $\tau = 0.02$ is 0.127. It shows that a normal interval at the same nominal level covers 0.939 on the draws where it produces an interval and 0.779 overall at 25 labels: the point draws account for the difference between the two, and the shortfall below 0.95 on the non-degenerate draws is the normal approximation itself. It shows that sampling the largest confidence gaps is worse than sampling at random. It does not show that pair selection is the main risk: in these data the pre-registered pair is also the best pair, and pair selection costs little coverage.

The case study does not show clinical benefit. The outcomes are model errors on public benchmarks. A clinical deployment would need external validation, a prospective study, and a risk-benefit analysis. The contribution here is a method for deciding whether a fusion gain is identified before deployment. The case study shows how the method behaves on real error patterns.

## 7. Discussion

### 7.1 The shared-error mass is operational

The shared error mass $q_{AB}$ is the bridge between the medical question and the identification theory. It caps the exclusive masses $a$ and $b$. When the errors are nested, the interval collapses to zero. When the shared mass is small, the interval can be wide enough to certify a gain. This is an operational statement about the joint error table. It is not a causal claim about image artifacts, labels, or biology.

The empirical share is large. The median $q_{AB} / q_A$ is 0.455, and the maximum is 0.808. A deployer who assumes independent errors will overestimate the repairable mass. The shared mass is not a second theory. It is the reason the identification question is not academic.

### 7.2 What certification is and is not

Certification is a statement about the counts. It says that every full table consistent with the counts gives the same side of the threshold. It is not a confidence interval. The counts $q_A$, $q_B$, $q_{AB}$, and $D$ are treated as known. In practice, they are estimated. A finite-sample version would combine the identification interval with sampling uncertainty in the counts. Our L3 analysis is a first step: it samples labels on the switch set and reports coverage, but it does not put sampling error on the pairwise table.

Certification is not a guarantee of clinical benefit. The outcomes are model errors. A rule that reduces errors on a public benchmark may not reduce harm in a hospital. A clinical deployment needs external validation, prospective study, and a risk-benefit analysis.

Certification is not a claim that fusion is bad. It is a claim that a fusion gain must be identified before it is deployed. Pairs that deploy, reject, or audit are all legitimate outcomes; what separates them is what the evidence supports.

### 7.3 Limits and boundaries

The analysis has several limits. The rule is fixed. We do not learn the rule from the data. The estimator is binary: it records whether each model is right or wrong, so a nine-class problem is compressed into a two-by-two table. The shared-error mass $q_{AB}$ is the mass where both models are wrong; it does not describe which wrong class either model chooses, and a structured label or a confusion pattern between specific classes is not modelled. The switch set is observed, but its definition is a choice; a different rule defines a different switch set. The confidence scores are not calibrated across models. Table 7 shows that the $\tau = 0.02$ policy is stable under percentile normalization, but a different switch set can change actions. A calibration study would make the raw comparison more defensible. The image collections are public benchmarks, and the 36 cells are not independent: the same two image collections and the same four feature sets are reused, and CRC-VAL-HE-7K appears twice, once at native resolution and once as PathMNIST renderings. The counts describe the pairs, not a population of hospitals.

The L3 intervals are discrete-aware, not normal, and their width follows a boundary rather than a preference. The normal form at the same nominal level covers 0.939, 0.947, 0.939, and 0.930 on the draws where it produces an interval, and 0.779, 0.857, 0.909, and 0.946 overall: it is too narrow even on those draws, and at small k it collapses to a point whenever the sample happens to be constant. The Clopper-Pearson form never collapses and holds coverage at every budget. In return it is wider than the best admissible procedure could be. The linear-program certificate of Section 4.2 gives a mean lower bound of 0.0181, 0.0127, and 0.0084 at 25, 50, and 100 labels, and the rule is 1.6, 1.5, and 1.5 times wider than that bound. The bound rises as the population grid is refined, so the factor is an upper end rather than a limit; the reading we defend is that the rule is within a factor of two of any procedure that holds coverage on the same populations. A conformal or exact bound on the identification interval itself, rather than on the switch-set mean, would be a natural extension. The pair-selection experiment draws 400 times per setting from a pool of 33 candidate pairs; the case-selection experiment draws 200 times per cell over 33 cells. The coverage numbers have wide uncertainty. We report the pattern, not a precise estimate.

The identification step treats the pairwise table as known, and the resampling above is the finite-sample check on the decisions. That check resamples patches, which treats patches from one slide as independent. The sealed prediction caches carry no slide or patient identifier, so a cluster bootstrap over slides cannot be run on these data. The design effect measured on the coverage side is 2.451 at the 50-label budget and 3.039 at the 100-label budget, so the true spread of the two endpoints is larger than the numbers above and the flip rates are lower bounds. A full treatment would estimate $q_A$, $q_B$, $q_{AB}$, and $D$ on patient-disjoint validation sets.

### 7.4 Deployment guidance

The results suggest a short checklist. Report the interval, not only the point estimate. State the threshold. Use audit when the interval crosses. Budget labels and check coverage under the exact rule that will be used at deployment, not under a normal approximation of it. Selecting the pair cost labels rather than coverage in these data, while selecting the cases by confidence gap broke the normal rule; pre-register the rule and the strata, and do not read a narrow interval from a selected sample as precision. Report refuted assumptions.

If the audit is too expensive, the deployer can lower the threshold or accept a wider interval. The method makes the trade-off explicit. It does not hide the cost of labels or the cost of a wrong deployment.

### 7.5 Relation to the literature and future work

The work sits between ensemble diversity, partial identification, and risk certification. Ensemble diversity describes the full table. Partial identification gives bounds from marginal information. Risk certification gives distribution-free guarantees under exchangeability. We use the first as a diagnostic, the second as the identification tool, and the third as a deployment logic.

Future work has four directions. First, extend the binary estimator to the multi-class confusion structure and to structured labels; we treat every error as one event. Second, learn the routing rule while keeping the certification honest. Third, study sequential audits, where labels are spent one batch at a time. Fourth, test the method on clinical data with patient outcomes.

## 8. Conclusion

Two models can look complementary and still share a large error mass. The pairwise error table does not identify the gain of a fixed routing rule. We derived the narrowest identification interval, showed how the shared mass caps the repairable mass, separated observation from assumption in the two dimensions of evidence, and turned the interval into deploy, reject, and audit decisions. On 36 medical model pairs, the rule certifies some gains, rejects some losses, and sends the rest to audit. A deployment decision should therefore rest on the interval, not on the promise of complementarity.

## Methods

### Data and predictions

We use two public tissue collections under three settings: NCT-CRC-9k (9,000 patches) and CRC-VAL-HE-7K (7,180 patches), the latter at native resolution and as the PathMNIST-7k 28-pixel rendering (7,180 patches). The colorectal collections follow the NCT-CRC-HE-100K collection [15]. PathMNIST is part of MedMNIST v2, whose test split for PathMNIST is the CRC-VAL-HE-7K collection [25]; we treat the two renderings as one image collection with two views.

The four feature sets are a 110-dimensional handcrafted reference (physics), ResNet18 [12], CTransPath [24], and Phikon [08]. For each setting, a RandomForest (500 trees, seed 42) produces one prediction and one confidence per case. The confidence is the maximum predicted class probability. We build the feature caches from public checkpoints. Their versions and preprocessing are part of the project record. We train no deep network for this paper, and none for the physics features.

The forest is trained per fold in the canonical orientation of the prediction caches: for each of the five stratified folds, one forest is trained on that fold's cases and applied to the complementary four folds, with later folds overwriting earlier predictions. Every case is thus scored by a forest that never saw its label, and by a forest trained on one fifth of the cases. This is not the standard out-of-fold orientation, in which a case is scored by a forest trained on the other four folds; Section 6.1 reports the difference in accuracy between the two orientations.

Each setting contributes 12 ordered pairs, for 36 cells. A pair is ordered: A is the base model, and B is the model that the rule may switch to. The reverse pair is a different cell with a different switch set.

### Switch set and counts

For a pair (A, B), a case enters the switch set $C$ when the two predictions differ and B has higher confidence than A. That is, $C$ contains the cases $x$ with $pred_A(x) \neq pred_B(x)$ and $conf_B(x) > conf_A(x)$. We also compute two variants for the sensitivity check in Section 6.5: the percentile rule replaces the raw comparison with each model's within-cohort rank percentile, and the disagreement rule uses every case with $pred_A(x) \neq pred_B(x)$.

We require at least 20 switch-set cases. For each cell we compute:

$$ D = m / n, q_A = (n_10 + n_11) / n, q_B = (n_01 + n_11) / n, q_{AB} = n_11 / n, (13) $$

where $n$ is the cohort size, $m$ is the number of switch-set cases, and $n_ij$ counts cases with A in state $i$ and B in state $j$ (1 = wrong, 0 = right). The masses are $a = q_A - q_{AB}$ and $b = q_B - q_{AB}$.

### Sharp interval

We compute the interval from Theorem 1. To check the closed form, we also solve a linear program. The program has seven variables (the eight cells with the both-right inside cell fixed to zero), five equality constraints (the total mass, $D$, $q_A$, $q_B$, $q_{AB}$), and nonnegativity. We maximize and minimize $\Delta = s_10 - s_01$. The closed form and the linear program agree in all 36 cells; the maximum gap is below $10^{-16}$.

For each endpoint we also build the explicit eight-cell table from the three-case construction in Section 3.2. We re-marginalize the table and check that it returns the observed $q_A$, $q_B$, $q_{AB}$, and $D$. The maximum residual is below 10⁻¹².

### Finite-label intervals

For the audit experiment, we draw $k$ cases without replacement from $C$. For each drawn case we observe $z_i = 1$ when B is right and A is wrong, $z_i = -1$ when A is right and B is wrong, and $z_i = 0$ when both are wrong. The estimate of the gain is $D \times mean(z)$.

The rule is discrete-aware. Write $a_+$ and $a_-$ for the number of drawn cases with $z = +1$ and $z = -1$, and let $k_eff = min(k, m)$. A Clopper–Pearson one-sided bound [27] at level $\alpha/4$ on the probability of a $+1$ case is $[cp_lo(a_+, k_eff, \alpha/4), 1]$ and on the probability of a $-1$ case is $[0, cp_hi(a_-, k_eff, \alpha/4)]$, because the difference of two such bounds spends four one-sided budgets and they must add to $\alpha$. Subtracting the second from the first gives the lower endpoint

$$ \Delta_lo = D \times [cp_lo(a_+, k_eff, \alpha/4) - cp_hi(a_-, k_eff, \alpha/4)], (14) $$

and the upper endpoint is the same expression with the two arms exchanged. The difference of two such bounds involves four one-sided statements — two arms, two endpoints — so each is computed at level $\alpha/4$: the four error budgets add to $\alpha$ in the Bonferroni sense [30], the interval covers $\Delta$ with probability at least $1 - \alpha$, and each single direction of the decision rule is covered with at least $1 - \alpha/2$. We use $\alpha = 0.05$, hence a tail budget of 0.0125. At the boundary counts the printed formula is undefined, and we use the conventions $cp_{lo}(0, k, \cdot) = 0$ and $cp_{hi}(k, k, \cdot) = 1$. Both are the standard limiting values, and both are what the code returns. Because the endpoints depend on counts rather than on the sample variance, the interval does not collapse on a constant sample the way a variance-based rule does. When the budget reaches the size of the change set every case is labelled, the population mean of $z$ is known, and the certificate is the exact point $\Delta$. Elsewhere no finite-population correction is applied: the with-replacement bound is already conservative, and dropping the correction keeps it so.

The normal form we report against in Section 4.2 and Section 5.4 is the one the discrete rule replaces: its standard error is $sd(z) / sqrt(k_eff) \times sqrt(1 - k_eff / m)$, and it is used with $z = 1.96$ at the 95% level. On these cells it collapses to a point whenever the drawn $z$ values are identical and the sample is incomplete; that is the failure the discrete rule removes. We repeat the draw {draws_l3} times per cell in the ladder experiment and {B_draws} times per cell in the comparison of sampling designs in Section 5.4. Coverage is the fraction of draws in which the interval contains the realized gain $D \times mean(z)$ over all cases in $C$, for the fixed finite cohort. It is a finite-population design coverage, not a guarantee for new patients. We also report the false-deploy rate (deploy when the true gain is below $\tau$) and the false-reject rate (reject when the true gain is at or above $\tau$).

The bootstrap arm resamples the $k$ labels with replacement, takes the 2.5 and 97.5 percentiles of the resampled means [07], multiplies the half-width by the finite-population correction, and centres the result on the sample mean. It is therefore a percentile half-width with a finite-population correction, not a percentile interval. The top-gap arm orders the switch set by the confidence gap $|conf_B - conf_A|$ and draws the $k$ cases with the largest gap. The stratified arm allocates labels proportionally across two halves of the same ordering. The uniform arm draws at random.

### Selection and sampling designs

Two experiments are reported in Section 5.4. The pair-selection experiment (panel A) draws 400 times per setting from a pool of 33 candidate pairs, at $k = 25, 50, 100$. The candidates are the ordered pairs within a setting; after the filter of at least 40 switch-set cases, 9 pairs are usable in CRC-VAL-HE-7K and 12 in each of the other two settings. In the pre-registered arm the pair is fixed before any label is drawn: we take the pair with the largest lower endpoint in the zero-label table, which is physics-to-phikon in all three settings, and spend labels only on the audit. In the same-label arm we draw $k$ labels, estimate the gain of every candidate pair on those labels, select the best one, and certify it on the same labels. In the split arm we draw $k$ labels for selection and a fresh $k$ labels for certification of the selected pair. Label cost counts every label spent per decision, including the labels used for selection. For the same-label arm we also record the selected pair, its estimated gain, and whether it is the truly best pair. Coverage is reported over the certified interval of the pair selected in each draw, so a draw can contribute a different pair in the two label-using arms.

Panel A uses the discrete-aware rule of this section. The case-selection experiment (panel B) uses the same 33 cells, a fixed pair per cell, 200 draws per cell, and four designs: uniform sampling without replacement, proportional allocation across two strata of the confidence gap, adaptive two-phase allocation (half the budget at random, then the better stratum, with both stages pooled into one estimate and one interval), and the top-gap sample. Panel B holds the interval rule at the normal form so that the four designs are compared under one rule; the discrete-aware counterpart of the largest-gap arm is the fourth row of panel A.

Neither experiment varies the switch-set rule, and the two panels condition on different sets of cells, so their coverage levels are not comparable.

### Software and reproducibility

The analysis uses Python 3.13.6, NumPy 2.3.3, and SciPy 1.16.2. The scripts are in the project repository. Each result file used in this paper has a SHA-256 seal and an Ed25519-signed receipt in the local provenance ledger. The receipts record the command, the script, the input and output hashes, the exit code, and the stdout. The numbers in the tables and figures come from those result files. The confidence-sensitivity check is `04_theory_advance/conf_sensitivity.py` with receipt `run_1ad1ee6f658c` and output `results_conf_sensitivity.json`. The experiments added in this revision live in `audit_before_fusion_20261126/revision/`; each of their receipts is listed in the change log, together with the table cells it supports.

### Ethics

The study is a secondary analysis of public, de-identified benchmark data released for research use. The tissue collections were assembled, annotated, and released by their original authors; we did not collect images, and we had no access to patient identifiers or clinical records. No ethics approval is required for a re-analysis of public data, and none was obtained for this work.

## Appendix A. Proof of Theorem 1

Let the eight cells be as in Table 2. The observed values are $D$, $q_A$, $q_B$, and $q_{AB}$. A compatible law is a nonnegative table with

$$ D = s_01 + s_10 + s_11, q_A = s_10 + s_11 + t_10 + t_11, q_B = s_01 + s_11 + t_01 + t_11, q_{AB} = s_11 + t_11. (16) $$

The outside cells are determined by the inside cells:

$$ t_10 = a - s_10, t_01 = b - s_01, t_11 = q_{AB} - s_11, t_00 = 1 - q_A - q_B + q_{AB}. (17) $$

The last term is nonnegative because $q_A + q_B - q_{AB} \le 1$. Therefore, the compatible laws are exactly the nonnegative tables with

$$ 0 \le s_10 \le a, 0 \le s_01 \le b, 0 \le s_11 \le q_{AB}, s_10 + s_01 + s_11 = D. (18) $$

This set is a polytope. The gain is $\Delta = s_10 - s_01$, a linear function.

We prove the upper endpoint. The lower endpoint follows by exchanging A and B.

Case 1: $D \le a$. Set $s_10 = D$, $s_01 = 0$, $s_11 = 0$. The table is feasible, and $\Delta = D$. The formula gives $min(D, a) - max(0, D - q_A) = D$, because $D \le a \le q_A$.

Case 2: $a < D \le q_A$. Set $s_10 = a$, $s_01 = 0$, $s_11 = D - a$. The table is feasible because $D - a \le q_{AB}$. The gain is $a$. The formula gives $a - 0 = a$.

Case 3: $D > q_A$. Set $s_10 = a$, $s_11 = q_{AB}$, $s_01 = D - a - q_{AB} = D - q_A$. This is nonnegative because $D > q_A$. It is at most $b$ because $D \le q_A + q_B - q_{AB}$. The gain is $a - (D - q_A)$. The formula gives $min(D, a) - (D - q_A) = a - (D - q_A)$.

In each case, the explicit table satisfies all constraints and returns the observed marginals. Therefore, the upper endpoint is attainable.

The lower endpoint is symmetric: replace $s_10$ by $s_01$, $a$ by $b$, and $A$ by $B$. The construction gives $\Delta = -min(D, b) + max(0, D - q_B)$.

The possible-table set is convex and compact. The image of a convex set under a linear map is convex, so the image of $\Delta$ is an interval. Both endpoints belong to the image. Therefore, every value between them is attained. Any interval that contains the image must contain both endpoints. No interval with a smaller width can contain all compatible gains. This proves that the interval is the narrowest possible.

**The binary case.** If $K = 2$, the both-wrong cell $s_11$ is empty on $C$. Two wrong models must predict the same wrong class, but on $C$ their predictions differ. The constraints become $s_10 + s_01 = D$, $0 \le s_10 \le a$, $0 \le s_01 \le b$. The gain is $2s_10 - D$. The upper endpoint is $2 min(a, D) - D$, and the lower endpoint is $-(2 min(b, D) - D)$. The $K \ge 3$ formula above is valid for $K = 2$ as an outer bound, but it is not sharp. The data in this paper have nine classes.

## Declarations

**Ethics.** This study is a secondary analysis of two public, de-identified benchmark collections, NCT-CRC-9k and CRC-VAL-HE-7K, the latter also used through its PathMNIST rendering. No new human subjects were enrolled, no identifiable patient data were accessed, and no clinical intervention was performed. Because these collections are public and de-identified, this work is not human-subjects research, and no institutional review board approval or approval number applies.

**Funding.** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing interests.** The authors declare no competing financial interests and no non-financial interests that could have influenced the work reported here.

**Author contributions.** Xiaoan Liu: theoretical derivation, formal analysis, software, experiments, writing -- original draft. Yuemin Xu: supervision, oversight of the study as a whole, writing -- review and editing. Both authors read and approved the final manuscript.

**Use of AI tools.** Two language-model assistants were used in the preparation of this work, and neither is an author. DeepSeek-V4.1-Flash was used to write analysis scripts that check whether every number in the manuscript matches the recorded computational output, to polish the prose, and to check English grammar and word choice. ChatGPT 6 Astra was used to check whether the derivations in the paper are consistent with the code that produces the results. No text and no result was accepted without review: each number in the paper is bound to a signed receipt in the project ledger, a script re-checks every binding before each rebuild of the document, and the authors take full responsibility for the content.

**Materials.** The prediction caches, analysis scripts, figure scripts, and sealed result files are archived at the repository and DOI given under Data and Code Availability. The provenance ledger records, for each result file, the command, the script digest, the input and output digests, and a signature.


## Data and Code Availability

Code, the three prediction caches, and every result file used in this paper are archived at https://github.com/starlight334/routing-gain-certification and deposited with a persistent identifier at Zenodo (DOI 10.5281/zenodo.24599059); the preprint itself is archived at https://doi.org/10.5281/zenodo.24620680. The repository holds the analysis scripts, the figure scripts, the sealed result files, and a manifest giving the SHA-256 of every file, so that any printed number can be traced to the file that produced it. It does not redistribute the source images: the three tissue collections are public benchmarks with their own terms. Feature caches are not included, because they can be rebuilt from the images with the scripts provided. A provenance ledger records, for each result file, the command, the script digest, the input and output digests, and a signature. We provide the full 36-cell table as a supplementary file, and the confidence-definition sensitivity results are in `results_conf_sensitivity.json`.

## References

[01] Angelopoulos, A. N., and Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.

[02] Blum, A., and Mitchell, T. (1998). Combining labeled and unlabeled data with co-training. In Proceedings of the Eleventh Annual Conference on Computational Learning Theory, pages 92–100.

[03] Boros, E., and Prékopa, A. (1989). Closed form two-sided bounds for probabilities that at least r and exactly r out of n events occur. Mathematics of Operations Research, 14(2), 317–342.

[04] Breiman, L. (1996). Bagging predictors. Machine Learning, 24(2), 123–140.

[05] Dietterich, T. G. (2000). Ensemble methods in machine learning. In Multiple Classifier Systems, pages 1–15.

[06] Dobra, A., and Fienberg, S. E. (2000). Bounds for cell entries in contingency tables given marginal totals and decomposable graphs. Proceedings of the National Academy of Sciences, 97(22), 11885–11892.

[07] Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall.

[08] Filiot, A., et al. (2023). Scaling self-supervised learning for histopathology with masked image modeling. medRxiv preprint 2023.07.21.23292757. DOI: 10.1101/2023.07.21.23292757.

[09] Fréchet, M. (1951). Sur les tableaux de corrélation dont les marges sont données. Annales de l'Université de Lyon, Section A, 9, 53–77.

[10] Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. In Proceedings of the 34th International Conference on Machine Learning, pages 1321–1330.

[11] Hailperin, T. (1965). Best possible inequalities for the probability of a logical function of events. American Mathematical Monthly, 72(4), 343–359.

[12] He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 770–778.

[13] Jacobs, R. A., Jordan, M. I., Nowlan, S. J., and Hinton, G. E. (1991). Adaptive mixtures of local experts. Neural Computation, 3(1), 79–87.

[14] Jordan, M. I., and Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. Neural Computation, 6(2), 181–214.

[15] Kather, J. N., et al. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. PLoS Medicine, 16(1), e1002730.

[16] Kuncheva, L. I., and Whitaker, C. J. (2003). Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy. Machine Learning, 51(2), 181–207.

[17] Lakshminarayanan, B., Pritzel, A., and Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. In Advances in Neural Information Processing Systems, pages 6402–6413.

[18] Madras, D., Pitassi, T., and Zemel, R. (2018). Predict responsibly: Improving fairness and accuracy by learning to defer. In Advances in Neural Information Processing Systems, pages 6147–6157.

[19] Manski, C. F. (2003). Partial Identification of Probability Distributions. Springer.

[20] Mozannar, H., and Sontag, D. (2020). Consistent estimators for learning to defer to an expert. In Proceedings of the 37th International Conference on Machine Learning, pages 7076–7087.

[21] Nigam, K., and Ghani, R. (2000). Analyzing the effectiveness and applicability of co-training. In Proceedings of the Ninth International Conference on Information and Knowledge Management, pages 86–93.

[22] Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. In Advances in Neural Information Processing Systems, pages 13969–13980.

[23] Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.

[24] Wang, X., et al. (2022). Transformer-based unsupervised contrastive learning for histopathological image classification. Medical Image Analysis, 81, 102559.

[25] Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 10, 41.

[26] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. DOI: 10.1023/A:1010933404324.

[27] Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika, 26(4), 404–413.

[28] Hartley, H. O., and Rao, J. N. K. (1962). Sampling with unequal probabilities and without replacement. Annals of Mathematical Statistics, 33(2), 350–374.

[29] Hájek, J. (1971). Comment on "An essay on the logical foundations of survey sampling" by D. Basu. In V. P. Godambe and D. A. Sprott (eds.), Foundations of Statistical Inference, Holt, Rinehart and Winston, 236.

[30] Bonferroni, C. E. (1936). Teoria statistica delle classi e calcolo delle probabilità. Pubblicazioni del R. Istituto Superiore di Scienze Economiche e Commerciali di Firenze, 8, 3–62.
