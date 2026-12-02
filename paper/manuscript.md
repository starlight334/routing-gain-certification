# Certifying Routing Gain under Partial Identification: Sharp Intervals, Finite-Label Audits, and a Linear-Program Lower Bound

Xiaoan Liu$^{1}$, Yuemin Xu$^{1,*}$

$^{1}$ School of Basic Medical Sciences, Gansu Medical College, Pingliang, Gansu, China

Correspondence: jizhuwodeshe@163.com

ORCID: Xiaoan Liu 0009-0009-2516-7476; Yuemin Xu 0009-0000-3779-1772

## Abstract

A routing rule switches a case from one model to another when the two predictions disagree and the second model is more confident. The counts a team can estimate before deployment do not pin the gain down: many admissible eight-cell tables on the switch set agree with the same four counts and give different gains. We derive the narrowest interval that must contain the gain of a fixed rule, show that no narrower interval can, and give a table that reaches each endpoint. A ceiling follows from the same argument: a switch cannot gain more than the first model's exclusive error mass, $q_A - q_{AB}$, because errors that the second model also makes cannot be repaired. In the 36 cells the median shared share $q_{AB}/q_A$ is 0.455, so about half of that ceiling is spent before a single label is collected. **The non-identifiability theorem** states that when both exclusive error masses are positive, no function of the four counts determines the gain, so the interval is the sharp label-free summary the counts support. Labels or an additional identifying assumption are required to narrow it. The identification step uses no new labels.

The interval also carries a decision: deploy when it lies wholly above a threshold, reject when it lies below, and ask for labels when it crosses. We build it from 25 to 100 labels per cell. Clopper-Pearson bounds at a nominal 95 percent level never collapse to a point and leave part of the error budget unused. Spending what is left makes all 33 cells narrower, by a median factor of 0.806, and coverage does not move. A minimax linear program gives a finite-population lower bound on the expected width of any procedure that holds that coverage on the same cells, and the rule stays within a factor of two of that bound.

On 36 directed model-pair cells from two public tissue collections, one evaluated under two renderings, the rule at a zero threshold certifies 13 gains, rejects 7, and sends 16 to audit. Because the confidence rule determines the switch set, it is part of the estimand rather than a preprocessing step. Data-dependent case selection can break coverage; fresh labels on the selected decision restore it, and reusing the selection labels does not. Benchmarks in pathology and four other modalities illustrate the framework. Because the calculation needs only predictions, confidence scores, and a small label budget, it applies to any pair of models that scores the same cases.

**Keywords:** model fusion; error complementarity; shared error mass; partial identification; certification; routing; medical AI

## 1. Introduction

Several prediction models are often available for the same clinical task, and their errors overlap only partly. A second model is worth deploying only if it corrects cases where the first one fails. When the two predictions disagree, a hospital can switch from the first model to the second on a switch set $C$. The rule is easy to state. However, whether it raises accuracy on new cases is rarely tested before deployment. The deployment question is not which model is more accurate but whether the gain of the switch is identified before deployment: we certify the gain of switching between two models, rather than infer it from their standalone accuracy. The shared part of the two error masses is $q_{AB}$.

Three consequences follow. First, the four observed counts do not identify the gain. The same marginal error rates, pairwise error rate, and switch-set size can support deploy, audit, or reject. Therefore, the estimand is an interval, not a point. Second, a more accurate second model can be less deployable. A valid eight-cell table shows a second model that is more accurate overall but adds more errors than it repairs on the switch set. This reversal is a property of the identification problem; we do not observe it in the 36 cells studied here. Third, a narrower interval is not automatically a better basis for a decision. It may come from a stronger assumption, or from a sampling interval with poor coverage. Width alone cannot justify a decision.

We do not propose a new fusion architecture. We give a decision language: an interval over possible joint tables, a deploy/reject/audit action, and a label budget for audits. The rest of the paper shows what this language buys and what it costs.

We name the central statement of the paper the complementarity ceiling. For a fixed switch set, the gain of any such rule obeys $\Delta \le min(D, q_A - q_{AB})$, and symmetrically $\Delta \ge -min(D, q_B - q_{AB})$ (Theorem 1). It is a law of the counts rather than of the models. It follows from the definitions of the four counts alone, so it holds for any two predictors, on any data, whatever their architecture, training procedure, or task. What it says can be put in one question and one answer. How much of the first model's error does the second model also make? That mass is unrecoverable, and no gate, no ensemble weight and no label budget can turn it into a gain. Everything else in the paper measures that mass, certifies what is left of the ceiling, and prices the labels.

The method asks for little, and that is what makes it travel. It never sees the training data, the gradients, or the parameters of either model; it sees the two predictions on each case, the two confidence scores, and a label budget of 25 to 100 cases per cell. Any pair of models that scores the same cases can be placed in it, whatever the architecture, whatever the task, and whether or not the deployer trained either model. The arithmetic is a set of counts and a few binomial bounds, so the cost that a deployment pays is labels, not computation and not retraining. What it returns is a decision with a stated threshold: deploy the switch, keep the first model, or buy labels on the cases where the answer is still open.

> **Three terms used below.** *Identification* asks what the four counts can and cannot pin down. A decision is *certified* when every full table consistent with the counts gives the same side of the threshold. An *audit* collects labels on selected cases to narrow the interval.

![Figure 1](figures/fig1_deployment_paradox.png)

**Figure 1.** Two models may fail on different cases yet share a large error mass. Model A makes stain and nucleus errors; Model B makes texture and deep-feature errors. Blur, tissue folds, and label ambiguity can defeat both. In short, the repairable region is the part one model can fix in the other. Complementarity is not certification: a deployer needs a gain interval, not a promise of diversity. Conceptual illustration; categories are examples, not measured.

## 2. Related Work

### 2.1 Ensembles, mixture of experts, and routing

A large literature asks how to combine models. Bagging, boosting, and random forests combine many base predictors [05, 06, 08]. Mixture-of-experts models assign each input to an expert through a gate, so the gate is input-dependent rather than a fixed rule [18, 19]. The router in this paper is given rather than learned; the question is what its measured gain is allowed to certify. Learning-to-defer methods learn when to hand a case to an expert. Ensembles are fitted on training data and evaluated on held-out cases [05, 08]; a mixture-of-experts gate is trained jointly with its experts [18, 19]; learning-to-defer learns a deferral policy and is evaluated on held-out cases [23, 25]. That line studies consistency of surrogate objectives [25], and the deferral framework itself goes back to [23]. They usually assume that the gain of the combination is defined and can be estimated from a test set.

Our question comes before that step. We ask whether the gain of a fixed routing rule is identified by the four counts that a deployer can estimate from a labeled validation set before deployment. First of all, the contribution is not another combination rule. It is a statement of what such counts can and cannot certify, together with the decision layer that follows. A test-set gain is an estimate for one full table. It is not a statement about all full tables that agree with the observed counts. The distinction matters when the validation set is small, when labels are scarce, or when the deployment population differs from the validation population.

### 2.2 Co-training, multi-view learning, and error complementarity

Co-training uses two views of the same input to label unlabeled data [02, 26]. Multi-view learning assumes that the views are conditionally independent or complementary. Diversity measures such as disagreement, the Q-statistic, and Cohen's kappa describe how often two classifiers differ [21]. These tools are useful for describing error patterns. They do not tell us the mass that one model can repair in the other, and they do not identify the gain of a fixed routing rule. In particular, a diversity measure alone cannot identify the conditional repair mass inside the switch set; the marginal and joint error rates together identify only the global mass of cases that one model gets right and the other gets wrong.

Complementarity itself is directional and protocol-dependent. A model is complementary to another model only relative to a target error event and a deployment rule. B may repair A on one subset of cases while A repairs B on a different subset, and the two masses need not be equal. We make this dependence explicit in Section 3.1 and use it to link shared errors to the routing gain.

We do not solve co-training convergence or prove that two views are independent. This paper asks the question that comes before deployment: is the collaboration gain certifiable from the evidence available at that point? A positive answer can justify a deployment. A negative answer can justify an audit or a rejection.

### 2.3 Partial identification and risk certification

Partial identification studies what can be learned when the target is not point identified. Fréchet [12] and Hailperin [14] bound the probability of a logical function of events from the marginal events, which is the widest interval those margins alone allow; Boros and Prékopa [04] give closed-form bounds for the probability that at least $r$ of $n$ events occur; Dobra and Fienberg [09] bound cell entries of contingency tables given their margins; Manski [24] treats such bounds as the object of inference. Conformal prediction gives distribution-free coverage under exchangeability [01, 28]. Calibration and deep ensembles are common ways to estimate model uncertainty [13, 22, 27], but, as Section 3 shows, none of them constrains the joint error table. These lines of work show that a valid statement can be an interval, a bound, or an abstention rather than a point.

We use the same logic, but we apply it to the gain of a multi-model routing rule, and we add three things that the bound literature does not give for this object: the interval as an explicit linear program, a finite-label interval whose coverage holds at every budget, and a certificate on how narrow any such interval can be. First, the object is the difference between the risk of the base model and the risk of the rule. Second, the observed information is the pairwise error table and the size of the switch set. Third, the output is the narrowest identification interval and a deploy, reject, or audit action. Existing work optimizes collaboration under specified assumptions; we audit whether the collaboration gain is identified under the information available before deployment.

## 3. Theory

### 3.1 Setting and notation

Let A and B be two classifiers, and let $P$ denote probability under the validation population. Each case has a label in one of $K$ classes. In our data $K = 9$. The theory below assumes $K \ge 3$. A classifier is either right or wrong on a case. Let $E_A$ be the event that A is wrong, and let $E_B$ be the event that B is wrong. We write $E_A^c$ for the event that A is right, and $E_B^c$ for the event that B is right. As for the error rates, they are $q_A = P(E_A)$ and $q_B = P(E_B)$. The shared error rate is $q_{AB} = P(E_A \cap E_B)$. Throughout, $q_A$, $q_B$, $q_{AB}$, and $D$ are population quantities for the validation population. In practice they are estimated from a labeled validation set. The rule uses no labels on the deployment population. When we say zero new labels, we mean zero labels beyond that validation table.

A fixed routing rule R uses A on some cases and B on the other cases. The rule switches from A to B on a set $C$. The set $C$ is observed: the rule is a function of the predictions and the confidence scores, not of the labels. Let $D$ be the size of the switch set, so $D = P(C)$. We write $A\to B$ for a rule that uses A as the base model and switches to B on $C$. In prose we say that the rule switches from A to B. The rule uses B on C and A outside C. The risk of A is $P(E_A)$. The risk of the rule is $P(E_A \cap C^c) + P(E_B \cap C)$. The gain of the rule is

$$ \Delta_C = P(C \cap E_A) - P(C \cap E_B), (1) $$

where $\Delta_C$ denotes the gain of the rule relative to using A on every case. A positive $\Delta_C$ means the rule removes more errors than it adds, and a negative one means it adds more errors than it removes. When $C$ is fixed we write $\Delta$ for $\Delta_C$.

Define the directional repair masses

$$ r_{B\to A} = P(E_A \cap E_B^c) = a, \quad r_{A\to B} = P(E_A^c \cap E_B) = b. (2) $$

The mass $r_{B\to A}$ is the part of A's error mass that B does not share. The mass $r_{A\to B}$ is the part of B's error mass that A does not share. The shared mass $q_{AB}$ is the common blind-spot mass. The name is operational. It is the joint error mass, not a proven image artifact or biological mechanism. The three numbers satisfy $q_A = a + q_{AB}$ and $q_B = b + q_{AB}$.

Complementarity is not one number. It is directional and conditional on the rule. Let

$$ r_{B\to A\mid C} = P(E_A \cap E_B^c \mid C), \quad r_{A\to B\mid C} = P(E_A^c \cap E_B \mid C) (3) $$

be the directional repair masses inside the switch set. In this way, the realized gain is the difference of the two conditional masses, scaled by the size of the switch set.

**Proposition 1 (Directional decomposition).** With the notation above,
$$ \Delta_C = D (r_{B\to A\mid C} - r_{A\to B\mid C}). (4) $$
The quantities $r_{B\to A\mid C}$ and $r_{A\to B\mid C}$ are conditional repair masses: the probability, given $C$, that one model is wrong and the other is right. They are not marginal error rates, and they are not ratios. The identity is exact for every compatible table.

*Proof.* Both sides equal $s_{10} - s_{01}$: $s_{10} = D r_{B\to A\mid C}$ and $s_{01} = D r_{A\to B\mid C}$. ∎

The decomposition separates four objects that are often conflated. The common blind-spot mass $q_{AB}$ is a property of the two models. The potential repair masses $a$ and $b$ are properties of the two models over the whole validation population. The conditional masses $r_{B\to A\mid C}$ and $r_{A\to B\mid C}$ are properties of the pair together with the routing rule. The realized gain $\Delta_C$ is the difference between those two conditional masses. A pair can have a large potential repair mass and still have a small or negative routing gain if the rule switches on the wrong cases.

A table of the four objects may help:

**Decomposition diagram.** Four objects in the routing-gain decomposition. The left pair describes what the models offer over the population. The right pair describes what the fixed switching rule realizes.

![Decomposition diagram: Four objects in the routing-gain decomposition](figures/table1_decomposition_infographic.png)

On C, the rule switches only when the two predictions differ. Therefore, A and B cannot both be right on C. This single fact drives the result. Table 1 shows the eight cells of the full table.

**Table 1.** The eight cells of the full error table. Inside C, the both-right cell is zero because the rule switches only when the predictions differ. The notation follows the text.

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

$$ \Delta = s_{10} - s_{01}, (9) $$

where $\Delta$ is the population gain, $s_{10}$ denotes the switch-set mass where A is wrong and B is right, $s_{01}$ denotes the mass where A is right and B is wrong, and $s_{11}$ denotes the mass where both are wrong. This mass cancels. The shared-error mass does not enter the gain directly. It enters through the caps that it puts on $s_10$ and $s_01$. Since $s_10$ is part of $a$ and $s_01$ is part of $b$, we have $0 \le s_10 \le a$ and $0 \le s_01 \le b$. Also $s_11 \le q_{AB}$. These three caps, together with $s_01 + s_10 + s_11 = D$, define all full tables that agree with the observed counts.

### 3.2 The identification interval

Our main result is an interval that contains exactly the gains compatible with the observed counts. We call it sharp because no narrower interval can contain every compatible gain; "sharp" is not a claim about statistical precision.

**The non-identifiability theorem.** Let a cell have $D>0$ and let both exclusive masses be positive. Then the four counts admit at least two full tables whose gains differ, and the set of gains they admit has the interval of Theorem 1 as its projection. Consequently no function of $(q_A, q_B, q_{AB}, D)$ determines $\Delta$: a procedure that reports a single number without labels is wrong on some admissible table, and any interval narrower than $[\Delta_{lo}, \Delta_{hi}]$ fails on one of the two tables that attain the endpoints. The theorem is what makes the ceiling a statement about knowledge rather than about models. The models may differ a great deal; what the counts fail to say is by how much their difference pays.

**Theorem 1.** Fix the observed values $q_A$, $q_B$, $q_{AB}$, and $D$, where $q_A$ is the error rate of A, $q_B$ is the error rate of B, $q_{AB}$ is their shared error rate, and $D$ is the size of the switch set. Assume $K \ge 3$ and the table is feasible: $q_A + q_B - q_{AB} \le 1$, $0 \le q_{AB} \le min(q_A, q_B)$, $max(0, q_A + q_B - 1) \le q_{AB}$, and $D \le q_A + q_B - q_{AB}$. Define $a = q_A - q_{AB}$ and $b = q_B - q_{AB}$. The set of gains that are compatible with these values is the interval $[\Delta_{lo}, \Delta_{hi}]$, where

$$ \Delta_{hi} = min(D, a) - max(0, D - q_A), (10) $$

$$ \Delta_{lo} = -min(D, b) + max(0, D - q_B). (11) $$

Both endpoints are attainable, and every value between them is attainable. No interval with a smaller width contains all compatible gains.

**Scope of the theorem.** The result is conditional on six things. First, $C$ is fixed before any label is seen. Second, $C$ is defined by prediction disagreement and a confidence rule, not by labels. Third, $C$ is a disagreement set, so the both-right cell is impossible. Fourth, $K \ge 3$. Fifth, $q_A$, $q_B$, $q_{AB}$, and $D$ are exact population values for the validation population. Sixth, the target is the gain of the fixed switching rule relative to A. However, the theorem does not cover learning $C$, selecting the pair on the same labels, training a gate, optimizing a continuous confidence threshold, or routing among more than two models. We treat pair selection separately in Section 5.4.

The interval is conditional on the validation table. For this reason, the four counts are treated as known; the interval does not include sampling error in the table itself. A full finite-sample confidence region over $q_A$, $q_B$, $q_{AB}$, and $D$ is a separate problem and is left to future work. The audit experiment in Section 5.3 adds sampling error only for labels drawn on $C$, not for the table.

The second feasibility condition is not an extra assumption about the data-generating process. It follows from the definition of the switch set. On $C$, the two predictions differ, so at least one model is wrong. Therefore, every case in $C$ belongs to $E_A \cup E_B$, and $D \le P(E_A \cup E_B) = q_A + q_B - q_{AB}$. A table that violates this inequality cannot come from a disagreement-based switch set. The first group of conditions is bookkeeping: $q_{AB} \le min(q_A, q_B)$ because the joint event is contained in each marginal event, and $q_{AB} \ge q_A + q_B - 1$ because the union of two events cannot exceed one. A cell that violates them is not a probability table.

The condition $K \ge 3$ also matters. With two classes, if both models are wrong, they must predict the same wrong class. On $C$ the predictions differ, so the both-wrong cell is empty. The formula above still gives a valid interval, but it is conservative. The sharp binary interval is narrower; we give it in Appendix A. The tissue collections in this paper have nine classes, so the theorem applies to them.

We give the proof in Appendix A. Here we explain the result and the three cases behind the formula. To make the gain as large as possible, we want $s_10$ large and $s_01$ small. The constraints limit how far we can go. There are three cases.

1. If $D \le a$, we can put all of C into the cell where B repairs A: $s_10 = D$, $s_01 = 0$, $s_11 = 0$. The gain is $D$.
2. If $a < D \le q_A$, we put $s_10 = a$ and $s_11 = D - a$, with $s_01 = 0$. This is feasible because $D - a \le q_{AB}$. The gain is $a$.
3. If $D > q_A$, we put $s_10 = a$ and $s_11 = q_{AB}$. The rest of C must be $s_01 = D - a - q_{AB}$, because the both-wrong cell is full. The gain is $a - (D - a - q_{AB})$, which equals $min(D, a) - (D - q_A)$.

These three cases give the upper endpoint. The lower endpoint is symmetric, with the roles of A and B exchanged. The constructions use only cells that are allowed by the observed table. Therefore, each endpoint is a real compatible gain, not a bound that is approached but never reached. Since the possible-table set is a polytope and the gain is a linear function, the projection is an interval. Any interval that contains the projection must contain both endpoints. This is why no narrower interval can contain every compatible gain.

Two qualifications belong with the word sharp. The first concerns information. The class of laws behind the interval is the set of laws that agree with the four summary counts; a law that carries more, such as the joint distribution of predicted classes inside $C$, is not in that class, and an interval built from it can be narrower. Sharpness is therefore relative to the counts, not to the data. The second concerns the sample. The projection is an interval because the population masses vary continuously. With $m$ cases the attainable gains sit on the lattice implied by integer counts, so a value strictly between the two endpoints need not be reachable by any table of $m$ cases, and the endpoints themselves are reached only up to that lattice.

In many cells, the formula is simpler. If $D \le q_A$ and $D \le q_B$, then both maxima are zero and

$$ \Delta_{hi} = min(D, a), \Delta_{lo} = -min(D, b). (12) $$

We call this the small-switch regime, $D \le q_A$ and $D \le q_B$. It holds in 12 of the 36 cells in our data. In the other cells, the switch set is large relative to the error rates, and the extra terms matter.

The interval can lie entirely above zero, entirely below zero, or cross zero. If $\Delta_{lo} > 0$, the rule helps under every compatible law. If $\Delta_{hi} < 0$, the rule hurts under every compatible law. If $\Delta_{lo} \le 0 \le \Delta_{hi}$, the sign is not identified. However, the interval does not say which law is true. It says which laws are compatible with the counts.

So the conditions are one object rather than four. Let $a = q_A - q_{AB}$, $b = q_B - q_{AB}$ and $c = q_{AB}$. A law compatible with the table is a triple $(s_{10}, s_{01}, s_{11})$ with $0 \le s_{10} \le a$, $0 \le s_{01} \le b$, $0 \le s_{11} \le c$ and $s_{10} + s_{01} + s_{11} = D$, and the gain is $\Delta = s_{10} - s_{01}$. The last of these inequalities is what makes the box non-empty; the other three say that $(a, b, c)$ can come from a table at all. Together they are compatibility conditions on the population, not four independent tests: a table that violates one of them is not a table that any law could generate, and a table estimated from a sample can violate one only because the estimates disagree with each other. Two consequences are used below. The interval is the whole of $[-D, D]$ if and only if $a \ge D$ and $b \ge D$: then both exclusive masses can absorb the entire switch set and the labels buy nothing. And the interval is a point when $a = b = 0$, that is, when every switch-case fails both models; then $\Delta = 0$ however the labels fall. Both readings are verified against the 36 cells and against 1,073 synthetic tables drawn from self-consistent counts, with no exception.

### 3.3 Shared-error mass limits certifiable repair

The shared-error mass $q_{AB}$ is the mass of cases where both models fail. It enters the theorem through $a$ and $b$. A large shared mass leaves little exclusive mass for either model. In the limit $q_{AB} = q_A = q_B$, we have $a = b = 0$. Then $s_10 = s_01 = 0$ for every compatible law, and $\Delta = 0$. Here the errors are nested. B is wrong only where A is wrong. Switching cannot repair anything in this case.

First, the shared mass is an operational quantity. A large $q_{AB}$ does not prove that the two models fail for the same image artifact, label error, or biological reason. It only says that their errors overlap in the validation population. Second, the same overlap can arise from different causes, and the present data do not separate them.

At the other extreme, $q_{AB} = 0$. Then $a = q_A$, $b = q_B$, and the interval is $[-min(D, q_B), min(D, q_A)]$ in the small-switch regime. The models never fail together. The only limit on the gain is the size of the switch set and the error rate of the model that takes over.

In general, the width of the interval is $\Delta_{hi} - \Delta_{lo}$. In the small-switch regime, the width is $min(D, a) + min(D, b)$. The shared mass reduces $a$ and $b$, so it can shrink the interval. A narrow interval is not automatically good. If the interval shrinks around zero, the data certify that the rule does not help. Certification depends on the side of the threshold, not on the width alone.

The shared-error mass is a descriptive quantity, not a causal mechanism. It explains why a large shared error mass caps the repairable mass. It does not say that every fusion fails. It says that when the shared mass is large, the data have less room to certify a gain.

**The complementarity ceiling.** For every full table compatible with the four counts, $\Delta \le min(D, a)$ and $\Delta \ge -min(D, b)$, with $a = q_A - q_{AB}$ and $b = q_B - q_{AB}$. The first inequality is the ceiling: the gain of a switch can never exceed the error mass that the first model has and the second model does not. When $q_{AB} = q_A$ the ceiling is zero and switching is useless, however different the two models look on individual cases. When $q_{AB} = 0$ the ceiling is the error rate of the first model itself. The two bounds are attained, so neither can be tightened without new information.

### 3.4 The set of possible joint tables

In fact, the observed table is a projection of the eight-cell joint distribution. Many eight-cell joint distributions give the same $q_A$, $q_B$, $q_{AB}$, and $D$. We call this set the possible-table set. The gain is a function on this set. It is not constant. Its image is the interval in Theorem 1.

Figure 2 shows the idea on a real cell. The observed table is from CRC-VAL-7k, model pair physics-to-resnet18. The three possible joint tables in panel (a) use the same four observed numbers and give gains $+0.0536$, $0.0000$, and $-0.0366$. The realized gain of this cell is $0.0387$. A deployer who saw only the table would not know which joint table is true. Panel (b) shows the feasible set in the $(s_10, s_01)$ plane. The gain is a linear function; its projection is the interval. Panel (c) shows the 36 real cells, sorted by the lower endpoint.

![Figure 2](figures/fig2_identification_fibre.png)

**Figure 2.** The set of possible joint tables. (a) One observed table from CRC-VAL-7k, physics-to-resnet18: $q_A = 0.1021$, $q_B = 0.0641$, $q_{AB} = 0.0274$, $D = 0.0536$. Three possible joint tables give gains $+0.0536$, $0.0000$, and $-0.0366$. Their inside-C cells are $(0.0536,0,0)$, $(0.0268,0.0268,0)$, and $(0,0.0366,0.0170)$ in the order $(s_{10},s_{01},s_{11})$. (b) The feasible set in the $(s_10, s_01)$ plane; its projection is the interval. (c) The 36 real cells, sorted by lower endpoint; bars are identification intervals, dots are realized gains.

The interval is not a confidence interval. It does not shrink when we collect more unlabeled data. The counts $q_A$, $q_B$, $q_{AB}$, and $D$ are already treated as known. More unlabeled data can make the counts more precise, but it cannot change the set of full tables that agree with them. It is also not a sampling interval for the validation counts; it is conditional on them. The interval shrinks only when we add an identifying assumption or labels. This is the subject of Section 4.

### 3.5 Relation to the bound from switch-set size alone, and to diversity

A simple bound is $|\Delta| \le D$. It follows from $\Delta = s_10 - s_01$ and $s_10 + s_01 \le D$ and uses only the size of the switch set. It is valid, but it is not the narrowest possible. As a result, the identification interval is a subset of $[-D, D]$. In the 36 cells, it is strictly inside $[-D, D]$ in every cell. The median identification width is $0.0187$. The median width of $[-D, D]$ is $0.0935$. The gain comes from the pairwise table. A deployer who knows only $D$ does not have it.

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

The assumption dimension, in turn, has its own levels. The one we study is **L2**, the non-harmfulness assumption $\Delta \ge 0$. It restricts the possible-table set to $\{P : \Delta(P) \ge 0\}$. It is not a new observation. The same validation table can refute it, and in our data it does so in 7 of 36 cells. We report L2 as an assumption-restricted interval, not as a higher rung of measured information.

### 4.2 Widths and coverage

Table 2 reports the median width at each level. The numbers come from the 36 directed model-pair cells in Section 6.

**Table 2.** The two dimensions of evidence. Widths are medians over 36 cells. L2 is an assumption on the target, not an observation; its median is over the 29 cells where the assumption is feasible. The L3 row is not an identification level: it is a nominal 95% finite-population interval for $\Delta$ built from $k$ labels drawn at random on $C$. The rule is discrete-aware: it forms a Clopper–Pearson bound on each of the two indicator arms of $z \in \{-1, 0, +1\}$ at level $\alpha/4$ on each of the four sides — two arms, two endpoints — so the four one-sided statements together cover $\Delta$ with probability at least $1 - \alpha$ (Section S3). The L3 width is the realized width of the reported procedure, averaged over 400 independent label draws in each cell and then taken as a median over cells. The interval is a point only when the budget reaches the change-set size, and there it is exact, because the population mean of $z$ is then known. Coverage is the fraction of draws in which the interval contains the realized gain, for the fixed finite cohort; it is coverage over repeated label draws without replacement from this cohort, not a guarantee for new patients or new hospitals. The last column counts the cells in which the mean L3 width is below the L2 width, out of the 29 cells where L2 is feasible. Widths are rounded to three significant figures.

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

At L0, the only observed number is $D$. The compatible gains fill the interval $[-D, D]$. One extreme table, all-repair, puts every switch-set case in the cell where B repairs A; the other, all-damage, puts every case in the cell where A repairs B. Both tables agree with $D$. What is more, the interval is the narrowest possible given $D$ alone. Its median width is 0.0935.

At L1, the pairwise table enters. The identification interval from Theorem 1 replaces $[-D, D]$. The median width falls to 0.0187. In every one of the 36 cells, the identification interval is strictly inside $[-D, D]$. The pairwise table removes a large part of the coarse uncertainty.

At L2, we impose the assumption that the rule is not harmful. The interval becomes $[max(0, \Delta_{lo}), \Delta_{hi}]$. This is an assumption-restricted identification interval, not a new observation. The assumption is feasible in 29 cells and refuted in 7. In the refuted cells, $\Delta_{hi} < 0$: every compatible law says the rule hurts. The median width over the 29 feasible cells is 0.0146. The assumption is testable, and the same data can refute it. It is not a free prior.

At L3, we spend labels on the switch set. We draw $k$ cases at random, observe whether A and B are right on them, and build the discrete-aware interval for $\Delta$. The estimated width of the procedure, averaged over 400 label draws per cell and then taken as a median over cells, is 0.0245, 0.0159, 0.00996, and 0.00648. At these four budgets the mean width is 32.5, 21.6, 14.3, and 9.0 in units of 0.001. The realized coverage is 0.997, 0.997, 0.998, and 0.999 at the four budgets, above the 95% nominal level everywhere.

We do not obtain this coverage by raising the nominal level. A normal interval at the same 95% level, with the finite-population correction, covers only 0.939, 0.947, 0.939, and 0.930 on the draws where it produces an interval. On a three-valued, heavily imbalanced $z$ the normal approximation is too narrow, and its failure is visible: 20.0%, 18.3%, 23.9%, and 40.1% of its draws collapse to a single point. Those point draws are of two kinds. When $k$ reaches the size of the switch set every case is labelled and the point is exact: these census draws are 2.8%, 8.3%, 19.4%, and 38.9% of draws and they always cover. Below that point, when one model repairs the other on almost every switch-set case, a small sample often returns the same $z$ on every case, the sample variance vanishes, and the interval collapses at a value that is not the population mean; those draws are 17.2%, 10.0%, 4.5%, and 1.2% of draws and cover none of them. A rule that depends on the sample variance cannot see this. The discrete-aware rule can, because it works with the count of $+1$ and $-1$ cases rather than with their variance. It does not collapse when a small sample happens to be constant.

A bootstrap half-width does not help, because a resampled interval built from a constant sample is still a point; the normal form and the bootstrap share this failure, and the discrete rule is the one rule in Section S3 that never returns a point. The discrete rule is wider than the 99% normal form we would otherwise have to pre-register. It buys a certificate that holds at 95% at every budget, and Section S3 reports both mean widths.

L3 does not always beat L2. With the realized widths, the L3 interval is narrower than the L2 interval in 7 of the 29 feasible cells at 25 labels, in 9 of 29 at 50 labels, in 21 at 100, and in 28 at 200. Against the L1 identification interval it is narrower in 20, 24, 33, and 35 of the 36 cells. Small label budgets can therefore be worse than the structural interval, because a conservative sampling interval can exceed the width that the pairwise table already identifies. This crossover is a budget question rather than a rule question. The median L3 width is 2.08 times the L2 width at 25 labels, 1.16 at 50, 0.70 at 100, and 0.44 at 200, so the structural bound is matched between 50 and 100 labels. The same data also bound how narrow any such interval can be. For a cell with m switch-set cases and a budget of k labels, a one-sided population puts all of the change on B's side, so the gain is $D u / m$ for u repaired cases, and a sample of k labels follows a hypergeometric law. A procedure that keeps coverage at least $1-\alpha$ for every admissible u is then a linear program: pick an interval for each possible sample count so that every population on a grid of u is covered, and minimise the worst-case expected width. Solving it per cell on a fifty-point grid gives a mean lower bound of 0.0181, 0.0127, and 0.0084 at 25, 50, and 100 labels. In other words, the discrete-aware rule is 1.8, 1.7, and 1.7 times wider. This is the quantitative form of the non-identifiability theorem: the counts leave a gap, labels close it at a rate that no procedure can beat by more than a small factor, and the factor is what a budget has to buy. Refining the grid raises the bound by roughly a tenth, so it is a sequence that tightens with the grid and has not reached its limit; what it does settle is that the realized width is within a factor of two of the smallest expected width that any procedure can guarantee at that coverage on the same cells. A two-point construction, meaning one pair of populations that any valid procedure must tell apart, could not show this, because it is first order and came out an order of magnitude below the rule. The label count a normal-theory calculation would ask for, evaluated with each cell's own variance, has a median of 39.0 labels over the 29 feasible cells; it is arithmetic and not a bound, and nothing here rules out a procedure that reaches the target width with fewer labels.

In this sense, a largest-gap sample, which takes the cases with the biggest confidence gap, shows the limit of what a sample can certify. Its bias sits in the estimate, not in the width. Section 5.4 compares case-level designs; labelling the cases with the largest confidence gap gives coverage 0.273 at 25 labels and 0.303 at 100 labels under the normal rule, against 0.756 and 0.900 for uniform sampling in the same experiment: the interval is centred on a selected sample mean, so the nominal coverage no longer refers to the cell. A narrow interval from a selected sample is not a valid interval, and no width accounting repairs it, because the estimand itself has moved.

![Figure 3](figures/fig3_information_ladder.png)

**Figure 3.** The two dimensions of evidence. (a) Interval width by level: L0 uses $D$; L1 adds the pairwise table; L2 imposes $\Delta \ge 0$ (29/36 cells); L3 adds 25–200 labels; L4 uses all labels. (b) Realized coverage of the nominal 95% discrete-aware intervals, whose only point draws are exact census draws.

### 4.3 What the dimensions do not say

A narrow interval is not automatically a more accurate one: if its coverage is low, it can be narrow and wrong. The L3 intervals are narrower than the L2 intervals in 7 of 29 cells at 25 labels, in 9 of 29 at 50, in 21 of 29 at 100, and in 28 of 29 at 200; their realized coverage is 0.997 to 0.999. The L2 interval is an identification statement under an assumption. The L3 interval is a sampling statement under a random-sample design. They answer different questions.

The dimensions do not rank assumptions as bad. An assumption can be useful when it is stated, tested, and reported. The L2 assumption is refuted in 7 of 36 cells. A paper that hides the refuted cells would report a narrower interval than the data support. The dimensions make the refutation visible.

Neither dimension dominates the other. Each shrinks the interval for its own reason, and each costs something different to obtain.

### 4.4 What the four-tail interval converges to

The interval in (14) is a finite-sample construction, and none of the paper's decisions needs asymptotics. A reader who works on inference will still ask what the construction converges to, because that is what separates a rule of thumb from an estimator. This subsection answers the question for the sampling scheme the paper uses: $k$ labels drawn without replacement from a fixed cell of $m$ cases, with $k/m \to \rho \in [0,1)$.

**Sampling model.** Let $z_i \in \{-1,0,+1\}$ be the gain the rule earns on case $i$ inside the switch set, so that $\Delta = D \mathbb{E}[z]$ with $D = m/n$.
Write $p_+ = \mathbb{P}(z=1)$, $p_- = \mathbb{P}(z=-1)$, $p_0 = 1 - p_+ - p_-$, and $\sigma^2 = p_+ + p_- - (p_+ - p_-)^2 = \mathrm{Var}(z)$, with $s_\pm^2 = p_\pm (1 - p_\pm)$. The indicator arms $X_+ = 1\{z=1\}$ and $X_- = 1\{z=-1\}$ are mutually exclusive, so $\mathrm{Cov}(X_+,X_-) = -p_+p_-$ and

$$ \sigma^2 = s_+^2 + s_-^2 + 2 p_+ p_-. $$

The signed sum therefore carries a negative covariance, and the sum of the arm deviations, $s_+ + s_-$, is larger than $\sigma$ by exactly the amount that covariance allows.

**Theorem 2 (design-based limit).** Take a sequence of finite populations of size $m \to \infty$, each observed through a simple random sample without replacement of size $k_m$ with $k_m/m \to \rho < 1$. Suppose the population proportions satisfy $p_{m,+} \to p_+$ and $p_{m,-} \to p_-$ with $\sigma^2 = \lim \mathrm{Var}(z_{{m},\cdot}) > 0$, and that $D_m \to D$. Then

$$ k^{1/2}(\hat{\Delta} - \Delta) \Rightarrow N(0,\ D^2 \sigma^2 (1-\rho)), $$

so the normal interval with a finite-population correction has limiting width $2 z_{1-\alpha/2} D \sigma (1-\rho)^{1/2} k^{-1/2}$ and limiting coverage $1-\alpha$. The sample variance of $z$ is consistent for $\sigma^2$ under the same limit, which is what makes the interval usable without knowing $\sigma$.

*Proof sketch.* Write $\hat\Delta-\Delta = D(\bar z - \mathbb E z)$. A sample of $k$ cases drawn without replacement from $m$ has $\mathrm{Var}(\bar z) = \sigma^2(m-k)/(k(m-1))$, which tends to $\sigma^2(1-\rho)/k$; the triangular-array central limit theorem for sampling without replacement then gives the normal limit whenever $\sigma^2$ stays bounded away from zero. The sample variance is consistent by the same expansion.

This statement is about a sequence, because a single fixed population has a fixed $z$-vector; what grows is the population relative to the sample. If repair cases become rare and the population variance tends to zero, the limit is degenerate and the normal approximation says nothing.

**Theorem 3 (what (14) converges to).** Under the same limit (14) has $\sqrt{k}\, w_k \to 2 z_{1-\alpha/4} D (s_+ + s_-)$. Two features set this apart from Theorem 2. The four single-sided budgets cost the factor $z_{1-\alpha/4}/z_{1-\alpha/2}$, and the construction applies no finite-population correction at all, so its limiting width does not depend on $\rho$. Its coverage does not tend to one. With $S = s_+ + s_-$,

$$ \lim P(\Delta \in I_k) = 2\Phi\left(\frac{z_{1-\alpha/4} S}{\sigma \sqrt{1-\rho}}\right) - 1, $$

which is strictly below one whenever $\rho < 1$ and $\sigma > 0$, and tends to one only as the sampling fraction tends to one. In other words, the interval is asymptotically conservative, not asymptotically tight, and the excess is a fixed amount rather than a vanishing one.

*Proof sketch.* Each arm interval has half-width $z_{1-\alpha/4}\sqrt{s_\pm^2/k} + o(k^{-1/2})$, because the Clopper--Pearson bound and the Wald bound agree to first order when the arm proportion stays away from $0$ and $1$; multiplying by $D$ and adding the two half-widths gives the stated limit. The coverage statement is then the probability that a normal deviate with variance $D^2\sigma^2(1-\rho)/k$ lands inside that half-width, which is the displayed $2\Phi(\cdot)-1$ with the argument $z_{1-\alpha/4}S/(\sigma\sqrt{1-\rho})$.

**How the two widths differ.** The ratio $S/\sigma$ measures what a union bound costs. The interval combines two marginal bounds and never uses the joint law of the arms, which is where the negative covariance sits; so it pays $s_+ + s_-$ where the signed sum needs only $\sigma$. Because $S^2 - \sigma^2 = 2(s_+ s_- - p_+ p_-) = 2\{\sqrt{p_+ p_- (1-p_+)(1-p_-)} - p_+p_-\}$, the ratio equals one exactly when $p_+ = 0$, $p_- = 0$, or $p_+ + p_- = 1$, and satisfies $1 \le S/\sigma < \sqrt{2}$ otherwise, with the upper end approached as both arms become rare. Bonferroni needs no independence assumption; the cost is that the joint structure is left on the table.

**Corollary (width against the Wald interval).** Let $R(p,\rho) = \dfrac{z_{1-\alpha/4}}{z_{1-\alpha/2}} \cdot \dfrac{s_+ + s_-}{\sigma} \cdot (1-\rho)^{-1/2}$. Then $R$ is the first-order ratio of the width of (14) to the width of the design-based Wald interval at the same budget, and $R \ge 1.1436\,(1-\rho)^{-1/2}$ at $\alpha = 0.05$, with $R \to \infty$ as $\rho \to 1$. Two limits on what the ratio means. It compares (14) with one procedure, the Wald interval, and says nothing about minimax width or about any optimality claim. It also does not explain the gap between (14) and the linear-program bound of Section 4.4: that bound is a worst-case width over a grid of populations, and the two are not on a common scale. At the sampling fractions the paper uses, $k/m$ ranges from a few percent to one half, so the last factor is at most $\sqrt{2}$.

*Proof sketch.* Divide the expansion of Theorem 3 by the Wald width of Theorem 2: the $D$ and the $k^{-1/2}$ cancel, leaving the three factors displayed. The bound follows from $S \ge \sigma$ and $z_{1-\alpha/4}/z_{1-\alpha/2} = 1.1436$ at $\alpha = 0.05$, and the first factor is one only when the two arms are equally large.

**Numerical check.** Table 3 reports a known-truth simulation on synthetic cells with $D = 0.25$, $4{,}000$ replications per budget, and budgets from $k = 100$ to $k = 1{,}600$. The four-tail interval covers the true gain in every replication, while the predicted limits, evaluated at the simulated parameters, lie between $0.99994$ and $0.99998$: $4{,}000$ replications cannot separate those from one.
The normal interval sits at its nominal level, and the measured width ratio against it falls from 2.15 to 2.07 as $k$ grows, approaching the predicted constant. The last row repeats the exercise at a different variance profile, where $S/\sigma$ is larger and the predicted ratio grows with it.

| budget $k$ | $(p_-, p_+)$ | coverage (14) | coverage, nominal | $S/\sigma$ | width ratio to Wald | predicted $R$ | predicted coverage limit |
|---|---|---|---|---|---|---|---|
| 100 | (0.30, 0.10) | 1.0000 | 0.9493 | 1.2638 | 2.15 | 2.04 | 0.999938 |
| 400 | (0.30, 0.10) | 1.0000 | 0.9503 | 1.2638 | 2.12 | 2.04 | 0.999938 |
| 1,600 | (0.30, 0.10) | 1.0000 | 0.9473 | 1.2638 | 2.07 | 2.04 | 0.999938 |
| 1,600 | (0.10, 0.10) | 1.0000 | 0.9527 | 1.3416 | 2.21 | 2.17 | 0.999979 |

**Table 3.** Known-truth simulation for the four-tail interval. The ratio column divides the mean width of (14) by the mean width of the design-based Wald interval at the same budget; the predicted $R$ is $c(p,\rho)$ evaluated at the simulated parameters, and the last column evaluates the coverage limit above.
Coverage is reported for $\Delta$, not for $\theta$. The replicates draw $k$ labels from $m = 2k$ cases, so the sampling fraction is $\rho = 0.5$ throughout, which is the value used for the predicted ratio and the predicted coverage limit.

Two readings follow. Because the interval is asymptotically conservative, the empirical gaps in Section 6 are not artefacts of a small sample. And the cost is attributable: four tails cost a factor 1.1436 at every budget, the missing covariance costs whatever $S/\sigma$ charges, and the missing finite-population correction costs nothing at small $k/m$ and everything as $k/m \to 1$. Recovering the covariance would require a joint interval for the two arms instead of two single-arm intervals combined by a union bound, which we do not pursue here: the use case draws a few dozen labels from cells of several hundred cases, and the rule needs the identification result of Section 3, not efficiency.

**How much room is left.** The theorems above say what the construction converges to. They do not say whether a procedure with a smaller width exists. On the width question something can be said: for each cell we compute a lower bound on the worst-case expected width of any procedure that keeps 95 percent coverage on that cell's switch set. The bound is a linear program. A procedure picks an interval for every possible number of repairs $x$ among the $k$ labels; the populations it has to cover put the repair count at a grid of values over $[0,m]$; the program minimises the largest expected width over those populations subject to coverage of at least $0.95$ on each of them. Because the grid is a subset of the populations a procedure must cover, the optimum is a valid lower bound for the whole class, and refining the grid can only raise it.

Solved per cell on a fifty-point grid and averaged over the 36 cells, the bound is 0.0181 at 25 labels, 0.0127 at 50 and 0.0084 at 100. The four-tail interval at the same budgets has mean width 0.0325, 0.0216 and 0.0143, so the rule is within a factor of 1.8 of any procedure that holds that coverage on the same cells. Two readings, both narrow. The bound is not a target: a procedure meets it only if it knows how many repairs the population holds, which is what the labels are for. And the gap is close to constant in $k$ rather than growing, which is what the decomposition above predicts: four tails cost 1.1436, the missing covariance costs the ratio $S/\sigma$, and the finite-population correction the construction omits costs the rest.

### 4.5 When the counts are themselves estimated

Theorem 1 conditions on four population counts. Three of them need labels:
$q_A$, $q_B$ and $q_{AB}$. The fourth, $D$, does not, because the switch set is defined by predictions and a confidence rule. Write $\theta=(q_A,q_B,q_{AB})$ and hold $D$ fixed. Then $\theta$ is estimated from a validation sample, and the identification interval is known only up to that estimation. Ignoring it understates the interval, which is the practical version of the worry raised after Theorem 1.

Projection carries the estimation error into the interval without a delta method. Let $\mathcal C_{1-\alpha}$ be a confidence region for $\theta$, let $\Theta$ be the feasibility set of Theorem 1, and set

$$ \mathcal J = \left[\inf_{\theta \in \mathcal C_{1-\alpha} \cap \Theta}\Delta_{lo}(\theta),\ \sup_{\theta \in \mathcal C_{1-\alpha} \cap \Theta}\Delta_{hi}(\theta)\right]. $$

**Theorem 4.** If $\Pr(\theta\in\mathcal C_{1-\alpha})\ge 1-\alpha$ then $\Pr(\Delta\in\mathcal J)\ge 1-\alpha$.

*Proof.* On the event $\theta\in\mathcal C_{1-\alpha}\cap\Theta$, Theorem 1 gives $\Delta\in[\Delta_{lo}(\theta),\Delta_{hi}(\theta)]$, and that interval is contained in $\mathcal J$.

**A remark on the kink.** Both endpoints contain a minimum and a maximum, so they are not differentiable where the small-switch and general regimes meet, and a delta method has nothing to differentiate there. The projection never differentiates either endpoint: it evaluates them on a set and takes an extremum.
A piecewise-linear function attains its extremum on the boundary of a convex region, so only the boundary of $\mathcal C_{1-\alpha}$ has to be searched.

**Corollary (decision error).** Route with $\mathcal J$: deploy if $\inf\mathcal J\ge\tau$, reject if $\sup\mathcal J<\tau$, and audit otherwise. Then $\Pr(\text{deploy}\mid\Delta<\tau)\le\alpha$.

*Proof.* Deploy implies $\Delta_{lo}(\theta)\ge\inf\mathcal J\ge\tau$ for every admissible $\theta$, so $\Delta\ge\tau$ on the event $\theta\in\mathcal C_{1-\alpha}$, whose complement has probability at most $\alpha$.

**Numerical check.** Table 4 reports the outcome. The simulation draws the four cell counts from a multinomial, builds an ellipsoidal region from the multinomial covariance, and projects. It uses 2000 replications per configuration, 4000 search directions per replication, and $D=0.3$. The true $\theta$ lies inside the region in 0.9465 to 0.9545 of replications, which is the calibration of the region itself. The projected interval covers the true gain in 1.0000 of replications in every configuration, and it is wider than the interval computed at the estimated counts by a factor 1.79 at $n=200$, 1.37 at $n=800$, and 1.18 at $n=3200$.

| validation size $n$ | table | projected width | width at estimated counts | ratio | $\theta$ inside region |
|---|---|---|---|---|---|
| 200 | T1 | 0.2598 | 0.1451 | 1.79 | 0.9545 |
| 800 | T1 | 0.2101 | 0.1533 | 1.37 | 0.9540 |
| 3200 | T1 | 0.1850 | 0.1569 | 1.18 | 0.9470 |
| 200 | T2 | 0.4890 | 0.2866 | 1.71 | 0.9510 |
| 800 | T2 | 0.4105 | 0.2926 | 1.40 | 0.9465 |

**Table 4.** Projection of the identification interval over a confidence region for the label-dependent counts. T1 has cell probabilities ($0.6,0.3,0.06,0.04$) in the order both correct, A wrong, B wrong, both wrong;
T2 has ($0.55,0.25,0.15,0.05$). Widths are means over replications.

Counting error is not ignorable at the validation sizes this paper can afford. At $n=200$ a valid interval is nearly twice as wide as the one computed at the estimated counts; the gap closes slowly, and at $n=3200$ it is still 1.18. Part of the width is the price of validity rather than of counting:
the region holds $\theta$ only with probability $1-\alpha$, and the true gain need not sit at an endpoint, so coverage of $\mathcal J$ is 1.0000 rather than the nominal level. A tighter construction would need a joint region for $(\theta,\Delta)$, or a one-sided bound built for the single decision at hand.
We do not attempt either here.

One limitation of the simulation. The region is built from the covariance at the true counts, so the numbers isolate the projection step and do not price the noise in an estimated covariance; with $\hat\Sigma$ the coverage of the region would drift slightly below nominal. The $D$ count is treated as known, which is accurate when the validation sample is the same cohort the switch set is scored on, and optimistic when it is not.

**Spending the budget that is left.** The interval of Section 3.2 is sharp in the counts it uses. The interval we use for decisions is exact, but exactness does not guarantee efficiency. We can measure how much of its error budget the Clopper--Pearson (CP) rule leaves unused.

Fix one pair. Call a table of the four counts compatible when it agrees with the margins that are known before any switch-set label is read:

$$\Theta=\{(u,v): u\le n(q_A-q_{AB}), \ v\le n(q_B-q_{AB}), 0\le m-u-v\le n\,q_{AB}\}$$

Here $u$ and $v$ are the two repair counts inside the switch set. For each compatible table we compute, by summation, the probability that the CP interval misses the gain. Over the 33 cells the largest such probability is 0.0231, while the allowed error is 0.05. On this data the rule uses at most half of the budget it has.

The rest can be spent. Let $e$ be the miss probability of a table and $b=0.05-e$ the part that is left. For each table we add to its rejection region the observations that CP still accepts and that are most likely under that table, until the added mass reaches $b$. Then we invert. Given the observed data we keep every table that is not rejected, and we report the smallest interval that contains the gains of all kept tables. The new rejection region contains the old one, so the new interval sits inside the old one, and the error is still at most 0.05. The step uses the same union bound as Section 4.7 and adds no assumption.

Table 5 gives six of the 33 cells; the rest are in the supplement. Every cell gets narrower, but the size of the gain depends on the cell. When the compatible set is small the gain is large: for physics to phikon on CRC-VAL the width falls from 0.0303 to 0.0052. When the set is large the gain is almost none: for physics to resnet18 on NCT-CRC there are 268,822 compatible tables and the width moves from 0.0770 to 0.0769. The reason is plain to see. If many tables fit the margins, the CP interval is already close to the identification interval, and there is little left to remove.

Coverage does not move. In the worst cell it is 0.9923 before and after, because the interval shrinks only by dropping tables that the budget already paid for.

We do not establish that this construction is best. Three properties are what the table supports: CP is exact, it does not use all of its budget, and the budget can be spent without losing the guarantee. The lower bound of Section 4.4 covers a different objective, so a per-cell median is not compared with it here.

**Table 5.** Refining the CP interval with its own error budget. Six of the 33 cells, with $k=25$ labels. Compatible tables are the tables that agree with the margins known before any switch-set label is read. Ratio is the refined width over the CP width. Coverage is exact and does not change.

| Pair | Compatible tables | CP width | Refined width | Ratio | Coverage |
|---|---|---|---|---|---|
| CRC-VAL physics→phikon | 195 | 0.0303 | 0.0052 | 0.173 | 0.9990 |
| CRC-VAL resnet18→phikon | 132 | 0.0196 | 0.0043 | 0.219 | 0.9964 |
| NCT-CRC ctranspath→phikon | 3,384 | 0.0088 | 0.0087 | 0.988 | 0.9984 |
| CRC-VAL physics→resnet18 | 49,422 | 0.0349 | 0.0347 | 0.996 | 0.9965 |
| PathMNIST physics→resnet18 | 178,149 | 0.0688 | 0.0686 | 0.998 | 0.9942 |
| NCT-CRC physics→resnet18 | 268,822 | 0.0770 | 0.0769 | 0.999 | 0.9965 |

### 4.6 Choosing the pair, reporting every pair, and stopping early

Everything so far fixes one pair before any label is read. Three common practices break that. Each has a cheap repair, and the repairs are not free.

**Selecting the pair.** Suppose the analyst certifies the pair with the largest point estimate, using the same labels. The selected pair is the one whose point estimate is largest, which favours pairs whose noise went up, so its interval no longer covers with probability $1-\alpha$. If $J$ pairs are compared and each is given a level $\alpha/J$ interval, the probability of any wrong certification is at most $\alpha$ by the union bound, and no assumption about dependence between pairs is needed.

**Reporting every pair.** The same correction covers a table that certifies all $J$ pairs at once: build each interval at level $\alpha/J$ and the chance that any of the $J$ statements is wrong is at most $\alpha$.

**Stopping early.** Labels often arrive in batches and the rule stops as soon as a decision is reached. A fixed-level interval is not valid under that rule: the decision is made at a random batch, and a rule that may look at $K$ batches has $K$ chances to be wrong. Splitting the level by $\alpha_k=6\alpha/(\pi^2k^2)$ at batch $k$ gives $\sum_k\alpha_k=\alpha$, so the probability of a false deploy at any batch is at most $\alpha$. The series is one choice among many; any $\sum_k\alpha_k\le\alpha$ works.

**What the repairs cost.** The simulation draws labels for $J=12$ pairs with $k=400$ labels each, at $D=0.3$, and repeats 4000 times. Covering the pair chosen by the largest point estimate gives 0.9657 with a per-pair interval and 0.9988 with a Bonferroni interval; the Bonferroni width is 1.58 times the per-pair width (0.0650 against 0.0412). For the stopping rule, a fixed level produces a false deploy in 0.0283 of repetitions and the spending series in 0.0030, while the share of repetitions that stop before the last batch falls from 0.23 to 0.02.

Multiplicity is not what binds at these budgets. With $k=400$ labels and $D=0.3$ the interval is about 0.0412 wide, which is larger than the threshold margin the rule is asked to resolve, so a near-threshold pair cannot be certified however the level is split; the observed coverage of the selected pair (0.9657) stays above nominal even though selection biases the point estimate upward. What the corrections do change is the decision: the Bonferroni width is 1.58 times larger, and the spending series removes early stopping almost entirely (0.23 to 0.02). Multiplicity becomes the binding constraint only once the interval is narrow enough to resolve the threshold, which is a statement about $k$, not about $J$.


### 4.7 One error budget for fixed, selected, simultaneous, and sequential decisions

The four decision settings share one object: a family of intervals indexed by a pair $j$ and a label batch $k$. Let $I_{j,k}$ be an interval for the gain of pair $j$ after batch $k$, and let $\mathcal H_{j,k}$ denote the information available when that interval is computed. Allocate nonnegative error budgets $\alpha_{j,k}$ with
$$
\sum_{j\in\mathcal J}\sum_{k\ge 1}\alpha_{j,k}\le\alpha.
$$
Construct $I_{j,k}$ at level $1-\alpha_{j,k}$, using either an interval built with the label budget fixed in advance or the projected interval from Section 4.5.

**Theorem 5 (master error-budget theorem).** Suppose each interval satisfies $\Pr\{\Delta_j\notin I_{j,k}\}\le\alpha_{j,k}$ for the indices that can be reported. Then, without any independence assumption,
$$
\Pr\{\Delta_j\in I_{j,k}\ \text{for every reported }(j,k)\}\ge 1-\alpha.
$$
Consequently, any rule that chooses a pair $\hat j$ from the observed data and a batch $\hat k$ from the observed history, and deploys only when $\inf I_{\hat j,\hat k}\ge\tau$, has
$$
\Pr\{\text{deploy and }\Delta_{\hat j}<\tau\}\le\alpha.
$$

*Proof.* The failure event is contained in the union of the events $\{\Delta_j\notin I_{j,k}\}$ over reported indices. The union bound gives $\Pr(\text{failure})\le\sum_{j,k}\alpha_{j,k}\le\alpha$. On the complement, all reported intervals contain their gains. Data-dependent selection and stopping therefore select a valid interval. A false deploy is a failure event.

In fact, the four cases are special allocations of the same budget. A fixed pair uses one index and one $\alpha_{j,k}$. Selecting after seeing all $J$ point estimates uses one batch and $\alpha_{j,1}=\alpha/J$. Reporting all $J$ pairs uses the same allocation simultaneously. For batches arriving over time, choose weights $w_k\ge0$ with $\sum_k w_k\le1$ and set $\alpha_{j,k}=\alpha w_k/J$; for one pair this reduces to the spending rule $\alpha_k=\alpha w_k$. The choice $w_k=6/(\pi^2k^2)$ gives the spending sequence used above. If the number of pairs is itself data-dependent, use a deterministic upper bound or allocate a summable budget to the pair index before observing the labels.

This theorem separates validity from efficiency. The union bound controls the probability of any incorrect reported statement, while the interval construction controls width. It does not make the intervals narrow, and it does not turn a post-selection point estimate into an unbiased estimate.

We evaluate the general object rather than two of its instances. Five allocations spend the whole budget on the same $J=12$ pairs at $k=400$ labels, and they differ only in how the budget is split (Table 6). Two of them choose their weights after seeing the point estimates, which the theorem allows: the union bound holds conditionally on any realised weight vector whose entries sum to at most $\alpha$, so the weights need not be fixed in advance. The rate at which any cell in the family deploys on a false gain is 0.0003 for the uniform split, 0.0000 for the concentrated one, 0.0005 for the proportional one, 0.0005 for the random one and 0.0000 for the degenerate one, against a budget of $0.05$: the guarantee does not depend on the split. What the split buys is different. Concentrating 60% of the budget on the pair that looks best raises the chance of at least one deploy from 0.997 to 1.000 at a cost in width on the other eleven pairs, and the proportional split buys the most deploys (1.509/12 on average) while leaving some pairs with a vacuous interval. The degenerate end is the useful warning: giving all of $\alpha$ to one fixed pair leaves a tight interval on that pair and deploys it 0.000 times per replication, because the budget was spent where nothing was decidable. A deployer should state the index set, the stopping rule and the weights; the weights must sum to at most $\alpha$, and they may depend on the labels already read.

**Table 6.** Five ways to spend the same error budget. Rows differ only in the vector $\alpha_{j}$ handed to the interval construction; every row spends exactly $\alpha=0.05$ of the $J=12$ pairs at $k=400$ labels, $D=0.30$, $\tau=0.02$. *FWER* is the share of replications in which some pair is deployed while its true gain is below $\tau$. *All cover* is the share in which all twelve intervals contain their gains. *Mean width* averages over the twelve intervals, so a pair that receives no budget counts at its vacuous width.

| Allocation | Weights | FWER | All cover | $P$(any deploy) | Mean deploys | Mean width |
| --- | --- | --- | --- | --- | --- | --- |
| Uniform | every pair $\alpha/J=0.0042$ | 0.0003 | 0.9878 | 0.997 | 1.343 | 0.0690 |
| Concentrated | 60% to the largest point estimate, rest even | 0.0000 | 0.9815 | 1.000 | 1.228 | 0.0738 |
| Proportional | weights $\propto$ the point estimate | 0.0005 | 0.9788 | 1.000 | 1.509 | 0.1711 |
| Random | Dirichlet$(1)$, fixed before the labels | 0.0005 | 0.9865 | 0.989 | 1.286 | 0.0729 |
| Single pair | all of $\alpha$ on one pair | 0.0000 | 0.9653 | 0.000 | 0.000 | 0.5537 |



## 5. Certification-First Routing

### 5.1 The decision rule

First of all, the interval is useful only if it changes a decision. Fix a threshold $\tau$. Second, the threshold is the smallest gain that makes the rule worth deploying. It is a policy choice, not a statistical parameter. It encodes the cost of a wrong deployment and the value of a correct one.

The certification-first rule has three actions:

- **Deploy** if $\Delta_{lo} \ge \tau$. Every compatible law gives a gain at or above the threshold.
- **Reject** if $\Delta_{hi} < \tau$. Every compatible law gives a gain below the threshold.
- **Audit** if $\Delta_{lo} < \tau \le \Delta_{hi}$. The compatible laws fall on both sides of the threshold.

We call a decision certified when every full table consistent with the counts gives the same side of the threshold. This is a statement about the counts, not a confidence statement, and it is not a guarantee of clinical benefit. Each threshold is a separate statement about one cell: the five rows of Table 7 are five such statements, and no statement in this paper is simultaneous over the 36 cells. A deployer who acts on all 36 at once needs a multiple-comparison correction that we do not supply. In other words, the counts leave no room for the opposite decision.

An audit collects labels on selected cases. It names the missing observation and a candidate labeling design. The label cost we report is empirical; we do not give a general formula for a budget that guarantees resolution. In this situation, the deployer can spend labels on the switch set, or lower the threshold, or abandon the pair. The choice stays explicit.

### 5.2 Zero-new-label decisions

We first apply the rule with the validation table and no new labels. The input is the pairwise table and the switch-set size. Table 7 reports the decisions at five thresholds.

**Table 7.** Zero-new-label decisions on the 36 directed model-pair cells. The intervals are the identification intervals from Theorem 1. The mean $\Delta$ is the realized gain of the deployed cells.

| $\tau$ | Deploy | Reject | Audit | Mean $\Delta$ of deployed |
|---|---|---|---|---|
| 0.00 | 13 | 7 | 16 | 0.0969 |
| 0.01 | 12 | 16 | 8 | 0.1046 |
| 0.02 | 12 | 18 | 6 | 0.1046 |
| 0.05 | 11 | 19 | 6 | 0.1097 |
| 0.10 | 4 | 29 | 3 | **0.1500** |

At $\tau = 0$, 13 cells deploy, 7 reject, and 16 audit. The 13 deployments are the pairs where the lower endpoint is above zero. The 7 rejections are the pairs where the upper endpoint is below zero: the rule is certified harmful relative to the base model. The 16 audits are the pairs where zero is inside the interval. The pairwise table does not identify the sign.

The 13 deployments are not spread across pairs. They are the pairs where the second model is much better than the first and the shared error mass is small. The 12 deployments at $\tau = 0.02$ are the physics-to-ctranspath and physics-to-phikon pairs, and the resnet18-to-ctranspath and resnet18-to-phikon pairs, in each of the three evaluation settings. Because two of the three settings are the same CRC-VAL-HE-7K images rendered at different resolutions (Section 6.1), these 12 cells carry the information of 4 pairs in 2 image collections. The rule is certified helpful when the second model is a strong encoder and the first model is a weaker reference.

The two renderings of CRC-VAL-HE-7K do not give identical decisions. At $\tau = 0$ the native-resolution setting deploys 5, rejects 3, and audits 4 of its 12 cells, while the PathMNIST setting deploys 4, rejects 2, and audits 6. At $\tau = 0.10$ the native-resolution setting deploys none of its 12 cells and the PathMNIST setting deploys 2. The decisions agree in direction but not cell by cell, so the second rendering is a robustness check, not an independent replication.

As $\tau$ rises, fewer cells deploy and the mean gain of the deployed set rises. At $\tau = 0.10$, only 4 cells deploy, with a mean gain of 0.1500. This is a precision-coverage trade-off. A high threshold buys a higher average gain by rejecting or auditing more pairs. A low threshold deploys more pairs, but some of them have small gains.

The 7 rejections at $\tau = 0$ deserve attention. They are cells where the rule is certified harmful. In each case, the second model is worse than the first on the switch set, and the interval is entirely below zero. This is a statement about the rule, not about the model: switching on these cases loses more than it gains.

### 5.3 Finite-label audits

An audit can be resolved with labels. We draw $k$ cases at random from the switch set, observe whether each model is right, and build the discrete-aware interval for $\Delta$ on the two indicator arms, at 95% nominal level. At $k = 25$, 50, 100, and 200, the mean width is 32.5, 21.6, 14.3, and 9.0 in units of 0.001.

The realized coverage is 0.997, 0.997, 0.998, and 0.999. The only point intervals are census draws, where every case in the change set is labelled and the point is exact, so no draw carries a certificate that can be wrong. The price of the guarantee is width: the mean width is 32.5 in units of 0.001 at 25 labels and 9.0 at 200, and it falls monotonically with the budget.

The audit rate at $\tau = 0.02$ falls from 0.127 at 25 labels to 0.091 at 50, 0.054 at 100, and 0.029 at 200. False certification is 0.000000 at every budget. More labels resolve audits, as expected. The width and the audit rate fall together. The cost is the label budget.

At $\tau = 0$ the policy is conservative. Its false-deploy rate is 0.000069 at 25 labels, and its false-reject rate is 0.000694 at 50 labels. At $\tau = 0.05$, the false-deploy rate is 0.000208 at 25 labels. In these 36 cells, a higher threshold makes a false deploy more likely, because the interval must clear a higher bar. This is an observed pattern in this grid, not a monotonicity theorem: the false-deploy rate depends on the joint distribution of the interval and the realized gain, and that distribution can change with the population. The deployer who chooses a high threshold should also choose a larger label budget, or accept a higher audit rate.

At $\tau = 0$ the audit rate is 0.210 at 25 labels, falling to 0.146, 0.081, and 0.080 at the larger budgets, while coverage stays at 0.997 or above. The rule therefore does not trade coverage for resolution. It is the width, not the coverage, that the budget buys. We do not offer a general formula for the required budget $k^*(\tau, \alpha, \text{cell})$. The cost depends on the cell, the threshold, and the distribution of the switch-set outcomes. The experiment reports candidate designs and their empirical cost, not a universal budget law.

### 5.4 Selection: which pair, and which cases

Two different selections are often confused. A deployer may pick the model pair out of many candidates, and a sampler may pick the cases to label. Theorem 1 is a statement about a fixed pair and a fixed, label-free switch set, so neither selection is inside its scope. We study them in two separate experiments. Panel A selects the pair and uses the paper's discrete-aware rule. Panel B selects the cases and holds the interval rule at the naive normal form, so that the four sampling designs can be compared like for like. The arms of the two panels condition on different cells and use different interval rules, so their coverages are not comparable with each other, and neither is comparable with the fixed-pair numbers of Section 4.2.

**Table 8 (panel A).** Selecting the pair under the discrete-aware rule. In total, the candidate pool is 33 ordered pairs (9 in CRC-VAL-HE-7K, 12 in NCT-CRC-9k, 12 in PathMNIST). Each of the three settings contributes 400 draws, so each arm is evaluated on 1200 decisions. Coverage is the realized coverage of the nominal 95% interval for the pair that the arm selects in that draw; label cost is the expected number of labels spent per decision, counting the labels used for selection. The pre-registered arm fixes the pair from the zero-label validation table and spends labels only on the audit. The last row does not select a pair. It samples cases within the pre-registered pair, and it is included so that the case-selection design of Section 5.4 can also be read under the exact rule.

| Arm | Coverage at 25 | Coverage at 100 | Labels per decision at 25 | Labels per decision at 100 | Median width at 25 |
|---|---|---|---|---|---|
| Pre-registered pair | 1.000 | 0.997 | 25.0 | 100.0 | 0.0544 |
| Same labels for selection and certification | 1.000 | 1.000 | 275.0 | 1053.7 | 0.0449 |
| Independent labels for certification | 0.999 | 0.999 | 300.0 | 1153.7 | 0.0544 |
| Largest confidence gap (case-level, fixed pair) | 1.000 | 1.000 | 25.0 | 100.0 | 0.0449 |

**Table 8 (panel B).** Selecting the cases under the naive normal rule. The experiment uses the same 33 cells, a fixed pair per cell, and 200 draws per cell. Coverage is the realized coverage of a nominal 95% normal interval. Widths are means over draws. Panel B holds the interval shape fixed on purpose: it asks what the sampling design alone does.

| Arm | Coverage at 25 | Width at 25 | Coverage at 100 | Width at 100 |
|---|---|---|---|---|
| Uniform | 0.756 | 0.0202 | 0.900 | 0.0097 |
| Stratified allocation | **0.762** | 0.0200 | **0.903** | 0.0096 |
| Adaptive two-phase sampling | 0.630 | 0.0235 | 0.808 | 0.0122 |
| Largest confidence gap | 0.273 | 0.0125 | 0.303 | 0.0052 |

**Panel A: selecting the pair.** Suppose a deployer has several candidate pairs and wants to pick the best one. If the same labels are used to pick the pair and to certify it, the fixed-pair guarantee no longer applies to the selected pair. The selection makes the observed gain look good, and the same labels cannot also certify it. A selection-safe procedure separates the two steps: it pre-registers the pair before any labels are drawn, or it splits the labels into a selection part and an independent certification part.

Across the 33 candidate pairs, pair selection turns out to be a mild risk, and this is worth stating plainly because it contradicts the usual expectation. The ordering below is exploratory rather than pre-registered. We looked at the cells first and then named the rule that picks the pair. The pre-registered pair is physics-to-phikon in all three settings. Its identification lower endpoint is the largest of the candidates, its realized gains are 0.0857, 0.1803, and 0.1338 with lower endpoints 0.0818, 0.1661, and 0.1178, and it is also the pair with the largest realized gain. In practice, the selected pair is the truly best pair in 93.7% of draws at 25 labels, 97.7% at 50, and 99.4% at 100. The mean optimistic bias of the selected pair's estimated gain is 0.000923 at 25 labels, 0.000202 at 50, and 0.000254 at 100. The pair ranking in this data is stable, because one pair wins by a wide margin; a winner's-curse argument that assumes near-ties would overstate the danger here.

Under the discrete-aware rule all four arms reach the nominal level: 1.000, 1.000, 0.999, and 1.000 at 25 labels, and 0.997 to 1.000 at 100. What selection costs here is not coverage but labels: pre-registration spends 25.0 labels per decision at 25 labels, while using the same labels for selection and certification spends 275.0 and independent certification spends 300.0 labels per decision, because every candidate pair must be labelled before it can be ranked. The median width is 0.0544 at 25 labels and 0.0167 at 100 for the pre-registered arm. Pair selection is therefore a budget question in this data, not a validity question.

**Panel B: selecting the cases.** Panel B keeps the naive normal rule and varies only the sampling design. Sampling at random covers 0.756 at 25 labels and 0.900 at 100. Allocating the sample across confidence-gap strata without using labels is statistically indistinguishable from random sampling at this sample size: 0.762 and 0.903, differences of 0.006 and 0.003, well inside the 0.025 minimum detectable difference of the panel. This is a legitimate design, because the strata are defined by the two models' confidence scores and not by labels.

Adaptive two-phase sampling is different and is not independent certification. The first half of the budget is drawn at random from both strata, the stratum with the better estimated gain is chosen, and the remaining budget is drawn from that stratum; both stages are then pooled into one estimate and one interval. The estimate therefore uses the labels that chose the stratum. Its coverage is 0.630 at 25 labels and 0.808 at 100, below the random-sample arm at the same budget. We report this as an allocation design with a coverage cost, not as a selection-safe procedure.

Sampling the largest confidence gaps is a boundary case rather than a design. Its width is the narrowest of the four arms, 0.0125 at 25 labels and 0.0052 at 100, and its coverage is 0.273 and 0.303. Here the interval is narrow because the sample is not representative, and the realized gain falls outside it in about three quarters of draws. A narrow interval from a selected sample is not a valid interval.

The comparison between the two panels is the point of the experiment. Under a rule that assumes a variance, non-random sampling breaks coverage: the largest-gap arm falls to 0.273. Under the discrete-aware rule the same arm covers 1.000 in panel A, because its interval is built from counts and is wide enough to absorb the selection. That is an empirical observation about these cells, not a theorem: a confidence interval computed on a non-random sample is still not a design-based interval. Splitting the budget does not by itself repair the bias, because the second sample is drawn from the same selected region. What repairs it is drawing the certification sample from the cell with known selection probabilities, or weighting the selected sample by the inverse of its selection probability. Neither is implemented here, so the largest-gap arm stays a boundary case rather than a design. The guarantee that survives selection is the audit itself, which spends labels until the interval is narrow enough to decide. The two panels therefore answer different questions, and their levels should not be compared.

<!-- pagebreak -->

### 5.5 Three decisions

Table 9 shows three cells from CRC-VAL-7k at $\tau = 0.02$. They are the three actions.

**Table 9.** Three real cells from CRC-VAL-7k at $\tau = 0.02$. The interval is the identification interval. The action follows the rule in Section 5.1. Here ctrans is short for ctranspath.

| Pair | $D$ | $\Delta_{lo}$ | $\Delta_{hi}$ | $\Delta$ | Action |
|---|---|---|---|---|---|
| physics→phikon | 0.0870 | 0.0818 | 0.0870 | 0.0857 | deploy |
| physics→resnet18 | 0.0536 | −0.0366 | 0.0536 | 0.0387 | audit |
| ctrans→physics | 0.0234 | −0.0234 | −0.0103 | −0.0160 | reject |

The deploy cell is physics-to-phikon. The rule switches 0.0870 of cases. Its interval is $[0.0818, 0.0870]$. The realized gain is 0.0857. At $\tau = 0.02$, the whole interval is above the threshold. The lower endpoint is 0.0818 in error-rate units. This is a strong, certified gain. The interval is narrow because phikon's error rate is low and its errors overlap little with physics.

Take the cell studied in Section 6.3. At $\tau = 0$ it deploys, and at $\tau = 0.02$ its interval crosses the threshold. An audit can spend labels on the switch set and narrow the sampling interval, but the structural interval remains, so the decision stays open until those labels are collected.

The reject cell is ctranspath-to-physics. The interval is $[-0.0234, -0.0103]$. The realized gain is −0.0160. At $\tau = 0.02$, the whole interval is below the threshold. The rule would replace a low-error model with a high-error model on the switch set. The data certify the loss.

![Figure 4](figures/fig4_certification_routing.png)

**Figure 4.** Certification-first routing. (a) Three real cells from CRC-VAL-7k at $\tau = 0.02$. Bars are identification intervals; dots are realized gains. The deploy cell has the whole interval above $\tau$; the audit cell crosses $\tau$; the reject cell is below $\tau$. (b) Labels on the switch set. Mean interval width (left) and audit rate at $\tau = 0.02$ (right) fall as the label budget grows.

### 5.6 Exact, simultaneous and design-weighted versions

Three variants of the interval are worth separating. They answer different questions and cost different amounts.

**Exact under the design.** The bound in Section 5.3 inverts a binomial tail, which treats a without-replacement draw as if it were with replacement. Inverting the hypergeometric tail instead gives an interval that is exact under the sampling design. Its two-sided coverage at the four budgets is 0.9947, 0.9950, 0.9938 and 0.9949, and its mean width is 0.0315, 0.0201, 0.0125 and 0.0073, against 0.0325, 0.0216, 0.0143 and 0.0090 for the binomial form. So the binomial interval is conservative rather than wrong, and the exact one is narrower at every budget. We keep the binomial form as the reported rule because the difference is small at every budget and the binomial tail is the definition used elsewhere in the paper; the exact form is reported here so that the cost of that choice is visible.

**Simultaneous over cells.** The 36 cells are 36 statements. If a deployer acts on all of them at once, the error budget has to be split across cells: $0.05/36$ per cell, still with four tails, gives a per-tail budget of 0.000347222. At $\tau = 0$ the action shares then move from 0.520, 0.368 and 0.113 for deploy, reject and audit, when each cell carries its own $\alpha$, to 0.503, 0.337 and 0.160. The correction costs about five points of audits. No statement in this paper is simultaneous in that sense.

**Design-weighted selection.** The largest-gap arm of Table 8 cannot be repaired by splitting the budget, because the bias is in the point estimate. It can be repaired by design, and the repair can be measured on the same cells. Drawing cases without replacement with probabilities proportional to the confidence gap and keeping the inclusion probabilities removes the bias: the Hájek [15] form moves it from +0.0122, +0.0109 and +0.0096 to -0.0009, -0.0003 and -0.0012 at 25, 50 and 100 labels. Coverage does not follow, because a systematic probability-proportional-to-size draw with one random start has no computable joint inclusion probabilities, and the Poisson linearisation that stands in for them is anti-conservative: coverage is 0.253, 0.254 and 0.209. Resampling that same sample does not repair it either (0.274, 0.286 and 0.281).

What does recover coverage is a design that admits a variance estimator, together with an interval that cannot collapse on a ternary outcome. Drawing one case from each of $k$ gap-ordered strata admits the Hartley–Rao paired estimator [16], a variance estimator built for a sample drawn without replacement; with it coverage reaches 0.715, 0.809 and 0.885. The residual failure is structural rather than arithmetic: because $z \in \{-1, 0, +1\}$, the two paired draws often return the same value, the variance estimate is exactly zero in 21.5, 11.1 and 17.2 percent of draws, and a zero-width interval cannot cover. Replacing the estimate by the distribution-free bound $\mathrm{Var}(z) \le 1$ — the right bound for a ternary $z$, not the quarter that belongs to a $0/1$ indicator — gives 0.990, 0.984 and 0.991, at widths 4.0, 4.1 and 4.4 times those of the deterministic arm. That arm is narrow because it is not a sample: it covers 0.273, 0.303 and 0.303. The selection bias is therefore removable by design. A valid interval for that design is available at a factor of about four in width, and the cheap alternative is not a cheaper version of the same guarantee but a different, uncovered statement.

## 6. A Real Medical Case

### 6.1 Data and models

We use two public tissue collections, evaluated under three settings. NCT-CRC-9k has 9,000 colorectal cancer histology patches. CRC-VAL-HE-7K has 7,180 patches held out from the NCT-CRC training collection. The PathMNIST-7k test set is a 28-pixel rendering of CRC-VAL-HE-7K, as documented in the MedMNIST v2 description of its splits [30]: both have 7,180 cases, their nine-class histograms are identical class by class (1338, 847, 339, 634, 1035, 592, 741, 421, 1233), and the sorted label vectors are equal, although the row order differs. We therefore treat PathMNIST as a second view of the same images rather than as an independent cohort, and we count two independent collections, not three. The three settings remain separate cells because the features are re-extracted at a different resolution. All collections are public benchmarks. They are not clinical deployment data, and they contain no patient records.

We use four fixed feature sets: a 110-dimensional handcrafted reference (physics), ResNet18 features, CTransPath features, and Phikon features. For each setting, a RandomForest (500 trees, seed 42) produces one prediction and one confidence per case. Here the confidence is the maximum predicted class probability. No deep network is trained or fine-tuned for this paper, and no network is trained for the physics features. We build these caches from public checkpoints. Their versions and preprocessing are part of the project record, and we do not re-derive them here.

The prediction protocol deserves a precise statement, because it is not the usual out-of-fold protocol. Cases are split into five stratified folds. For each fold $f$, a forest is trained on the cases of fold $f$ alone and used to predict the complementary four folds, and later iterations overwrite earlier predictions. Every case is therefore predicted by a forest that never saw its label, but also by a forest trained on one fifth of the data: in this implementation the 80% of cases in folds 0–3 are scored by the forest trained on fold 4, and the 20% in fold 4 by the forest trained on fold 3. Each forest is trained on 1,436 cases in the two 7,180-case settings and 1,800 in the 9,000-case setting. The usual protocol, which scores a case with a forest trained on the other four folds, gives different predictions on 5–9% of cases and higher accuracy: 0.931 versus 0.898 on CRC-VAL-HE-7K, 0.833 versus 0.787 on NCT-CRC-9k, and 0.875 versus 0.832 on PathMNIST, a gap of 3.3 to 4.6 points. The interval analysis is conditional on the predictions that were used, so we report the protocol and the gap rather than a single accuracy figure. The switch set is defined by disagreement and confidence. A case enters $C$ when the two predictions differ and the second model has higher confidence than the first. We require at least 20 switch-set cases. Each setting contributes 12 ordered pairs, for 36 cells in total, of which 33 have at least 40 switch-set cases.

This design answers a narrow question. Given two fixed models and a fixed routing rule, what can the observed table certify? It does not answer how to train a better router. It does not estimate the effect of fusion on patient outcomes. It tests the logic of certification on real error patterns.

### 6.2 Cohort-level results

In all 36 cells the identification interval is strictly inside $[-D, D]$. The median widths are the ones reported in Section 3.5. The pairwise table always adds information beyond the size of the switch set.

The median switch-set size $D$ is 0.0468. The median error rates are $q_A = q_B = 0.0445$. The median shared error rate is $q_{AB} = 0.0094$. The median exclusive mass is 0.0269. The median width is 0.0187, the minimum is 0.0039, and the maximum is 0.173. The widest intervals come from large switch sets in which the two models exchange errors in both directions. The narrowest come from small switch sets, or from a strong asymmetry between the two models that drives one of the two repair masses close to zero.

The shared-error mass is large. The median share $q_{AB} / q_A$ is 0.455. Its maximum is 0.808, and its minimum is 0.019. In the median cell, 0.455 of A's errors are also B's errors. In the most shared cell, 80.8% of A's errors are shared. This is the empirical reason the exclusive mass is limited. It is also the reason a promise of complementarity is not enough: a large part of the error mass may be common. This is an operational statement about $q_{AB}$. It is not evidence that the errors come from one image artifact, one label error, or one biological cause; the benchmark does not measure those mechanisms.

At $\tau = 0$, 13 cells deploy, 7 reject, and 16 audit. At $\tau = 0.02$, 12 deploy, 18 reject, and 6 audit. The 13 deployments at $\tau = 0$ are the pairs where the lower endpoint is above zero. The 7 rejections are the pairs where the upper endpoint is below zero. The 16 audits are the pairs where zero is inside the interval.

These counts are stable to about one decision. We resampled the cases of each cohort with replacement 1000 times, recomputed the four counts, the two endpoints, and the action. The expected number of the 36 decisions that flip is 0.878 at $\tau = 0$ and 0.001 at $\tau = 0.02$. Six cells keep an action whose margin to the threshold is smaller than three case-level standard errors, and two are smaller than one. The two fragile cells are the smallest switch sets in the study. ctranspath-to-phikon on CRC-VAL-HE-7K has $m = 35$, its lower endpoint is 0.000139 above zero, and the action flips to audit in 0.445 of redraws. phikon-to-resnet18 on the same collection, also $m = 35$, rejects with an upper endpoint 0.000557 below zero and flips in 0.305 of redraws. Both are reported as they stand; at $\tau = 0.02$ neither is fragile.

The 12 deployments at $\tau = 0.02$ follow a pattern. They are the physics-to-ctranspath and physics-to-phikon pairs, and the resnet18-to-ctranspath and resnet18-to-phikon pairs, in each of the three settings. It says that in these data, a strong encoder replacing a weaker reference has a certified gain. The reverse pairs, by contrast, are rejected or audited.

The 7 refuted cells at L2 are the cells where the assumption $\Delta \ge 0$ is false. They are not a small rounding error. They are 7 of the 36 cells. A paper that assumed a nonnegative gain without testing it would report a narrower interval than the data support.

### 6.3 Three actions

Table 9 and Figure 4a show the three actions on three cells from CRC-VAL-7k. The deploy cell is physics-to-phikon. The rule switches 0.0870 of cases, and the interval is $[0.0818, 0.0870]$. The realized gain is 0.0857. The lower endpoint is 0.0818 in error-rate units. At $\tau = 0.02$, the whole interval is above the threshold.

The audit cell is physics-to-resnet18. The interval is $[-0.0366, 0.0536]$, and the realized gain is 0.0387. The interval crosses the threshold, so the pairwise table does not decide the case: the rule may help or hurt. The decision stays open until labels are collected.

The reject cell is ctranspath-to-physics. The interval is $[-0.0234, -0.0103]$, and the realized gain is −0.0160. The rule would replace a low-error model with a high-error model on the switch set. The data certify the loss.

The three cells are not selected to be representative. They are the three actions. The full distribution is in Figure 2c. The same procedure produces all three actions, and the action follows from the interval and the threshold.

### 6.4 Diversity is not a decision rule

A diversity score is a summary of the full table. Disagreement, the Q-statistic, and kappa measure how often two classifiers differ or how their errors co-occur. These scores can be useful for describing a pair. They do not identify the gain of a fixed rule. Two full tables can have the same diversity score and different gains.

The interval uses the counts $q_A$, $q_B$, $q_{AB}$, and $D$. It does not use a diversity score. A pair can be diverse and still have a small exclusive mass. A pair can be less diverse and still have a certifiable gain. We do not rank pairs by diversity and then report the top pair as if its gain were identified. We compute the interval for each pair and apply the threshold.

### 6.5 The confidence scale

The switch set uses the comparison $conf_B > conf_A$. Raw confidence scores from different models are not on a common scale. A model that is systematically overconfident can enter the switch set more often. Because the interval is conditional on the switch set, the definition of $C$ matters. We check two alternatives to the raw rule. The percentile rule compares each model's confidence with its own within-cohort rank: a case enters $C$ when the predictions differ and B's percentile is above A's. The disagreement rule drops confidence entirely: every disagreement enters $C$. Table 10 reports the results.

**Table 10.** Sensitivity to the definition of the switch set. Each row recomputes the 36 cells from the sealed predictions with a different $C$. The action counts are at $\tau=0$ and $\tau=0.02$. The last two columns count the cell-action pairs that differ from the raw rule separately at each threshold, and then pooled over the two thresholds.

| Switch set $C$ | Actions at $\tau=0$ (deploy / reject / audit) | Actions at $\tau=0.02$ (deploy / reject / audit) | Median width | Median $\Delta$ | Changed at $\tau=0$ | Changed at $\tau=0.02$ | Pooled |
|---|---|---|---|---|---|---|---|
| Raw confidence | 13 / 7 / 16 | 12 / 18 / 6 | 0.0187352 | 0.0045265 | — | — | — |
| Within-model percentile | 12 / 12 / 12 | 12 / 18 / 6 | 0.0186812 | 0.0052228 | 6 of 36 | 0 of 36 | 6 of 72 |
| Disagreement only | 17 / 17 / 2 | 14 / 21 / 1 | 0.0115556 | 0.0 | 14 of 36 | 5 of 36 | 19 of 72 |

At the operating threshold $\tau = 0.02$, the raw and percentile rules agree on all 36 actions: 12 deploy, 18 reject, and 6 audit. At $\tau = 0$, six of the 36 actions differ under percentile normalization, so the pooled count is 6 of 72 and every change sits at the lower threshold. Dropping confidence is a larger change: 14 of 36 actions differ at $\tau = 0$ and 5 of 36 at $\tau = 0.02$, 19 of 72 pooled. The interval is conditional on $C$. A deployer should pre-register the switch-set rule and report the confidence definition. A calibration study would make the raw comparison more defensible; we do not have one here.

### 6.6 What the case study shows

First, the case study shows the procedure in action. It certifies 13 gains, rejects 7 losses, and sends 16 cells to audit at $\tau = 0$. It certifies 12 gains at $\tau = 0.02$. It shows that the shared-error mass is large in these models. It shows that a small label budget costs width rather than coverage: at 25 labels the mean interval width is 32.5 in units of 0.001, the coverage is 0.997, and the audit rate at $\tau = 0.02$ is 0.127. It shows that a normal interval at the same nominal level covers 0.939 on the draws where it produces an interval and 0.779 overall at 25 labels: the point draws account for the difference between the two, and the shortfall below 0.95 on draws that produce an interval is the normal approximation itself. It shows that sampling the largest confidence gaps is worse than sampling at random. It does not show that pair selection is the main risk: in these data the pre-registered pair is also the best pair, and pair selection costs little coverage.

Second, the case study does not show clinical benefit. Third, the outcomes are model errors on public benchmarks. A clinical deployment would need external validation, a prospective study, and a risk-benefit analysis. Finally, the contribution here is a method for deciding whether a fusion gain is identified before deployment. The case study shows how the method behaves on real error patterns.

### 6.7 The certificate against confidence routing and learned deferral

The certificate has to earn its place against two simpler alternatives: routing by confidence, and learning a deferral rule. We give every rule the same labels and score it on held-out cases. Each cell's switch set is split at random into $k$ labelled cases and the rest; the cell-level rules use the $k$ labels to decide the whole cell, the case-level rules use them to fit a rule that routes individual cases, and everything is scored by the error rate of the resulting system on the held-out cases. 200 draws per cell at each budget over 30 cells. Two ceilings bound the comparison: routing each case to the better model reaches 0.452 at 25 labels, and deploying exactly the cells with a positive gain reaches 0.276, because a cell-level rule cannot choose cases.

Table 11 gives the mean realised gain. The case-level rules obtain more gain than any cell-level rule, and the reason is the ceiling, not the method: at 25 labels the learned deferral rule reaches 0.274 against a case-level ceiling of 0.452, while the certificate reaches 0.186 against a cell-level ceiling of 0.276. At the same action space, the point-estimate rule alone, which deploys when the plug-in estimate of the gain exceeds the threshold, is not worse than the certificate: 0.208, 0.257 and 0.382 against 0.186, 0.245 and 0.380. What separates them is the error they make while deploying. Over the same draws the plug-in rule deploys a cell whose true gain is negative in 0.0039, 0.0008 and 0.0004 of draws, and the certified rule in 0.0000, 0.0000 and 0.0000.

So the certificate is not a gain-maximising procedure. It is a procedure whose deploys are certified, and the price of that is measurable: at 25, 50 and 100 labels it deploys 0.221, 0.288 and 0.436 of cells, sends 0.140, 0.092 and 0.051 to audit, rejects 0.639, 0.620 and 0.512, and its realised gain stays below the cell-level ceiling at every budget, by the margin shown in Table 11. A deployer who wants gain should route by confidence; a deployer who must state, before the labels arrive, what the rule will do when it is wrong should certify. In short, the two are answering different questions, and the comparison says so.

**Table 11.** Mean realised gain at matched label budgets, with held-out scoring. Certified and plug-in act on the whole cell; gap and L2D route individual cases. Ceilings are computed on the same held-out cases. False deploy counts the draws in which the rule deployed a cell whose true gain is negative.

| Rule | 25 labels | 50 labels | 100 labels |
| --- | --- | --- | --- |
| Case-level ceiling (oracle) | 0.452 | 0.480 | 0.543 |
| Learned deferral (L2D) | 0.274 | 0.320 | 0.423 |
| Confidence gap threshold | 0.251 | 0.306 | 0.411 |
| Cell-level ceiling (oracle) | 0.276 | 0.316 | 0.416 |
| Point estimate (plug-in) | 0.208 | 0.257 | 0.382 |
| Certified (this paper) | 0.186 | 0.245 | 0.380 |
| False deploys, plug-in | 0.0039 | 0.0008 | 0.0004 |
| False deploys, certified | 0.0000 | 0.0000 | 0.0000 |

A larger hypothesis class does not help at these budgets. Table 12 repeats the comparison with gradient-boosted trees and a small feed-forward network in place of the two logistic regressions, and with a direct ridge regression on the signed outcome. At 25 labels the boosted trees reach 0.237 and the network 0.239, against 0.435 for the logistic rule: fitted on a hundred labelled cases, the flexible learners mostly memorise them. The gap closes as labels arrive, 0.424 and 0.438 against 0.501 at 100 labels, and neither overtakes the simpler rule. The direct ridge regression tracks the logistic rule closely, 0.434, 0.459 and 0.500. The certified rule sits at 0.364, 0.396 and 0.462 over the same draws.

Ranking cases by a fitted score does not separate the rules either. Sweeping the routed fraction from zero to nine tenths and averaging the resulting system error over cells gives an area under the risk-coverage curve of 0.523 for the network, 0.524 for the ridge rule and 0.526 for the confidence gap: within a thousandth of each other, so on this data the choice of score hardly matters once cases are ranked. What the certificate adds is not a better ranking but a statement about what happens when the ranking is wrong.

The cell counts differ from Table 11 by budget, 32, 33 and 29, because a cell cannot supply more labels than its switch set holds; at 100 labels four cells drop out.

**Table 12.** The same comparison with flexible learners, held-out scoring, 15 draws per cell.

| Rule | 25 labels | 50 labels | 100 labels |
| --- | --- | --- | --- |
| Two logistic regressions | 0.435 | 0.459 | 0.501 |
| Gradient-boosted trees | 0.237 | 0.358 | 0.424 |
| Feed-forward network | 0.239 | 0.364 | 0.438 |
| Ridge regression on the signed outcome | 0.434 | 0.459 | 0.500 |
| Confidence gap threshold | 0.411 | 0.440 | 0.481 |
| Certified (this paper) | 0.364 | 0.396 | 0.462 |
| Cells used | 32 | 33 | 29 |
| Certified deploy share | 0.396 | 0.434 | 0.515 |

At larger budgets the certificate closes the gap. With 200 labels the certified rule reaches 0.594 against the cell ceiling of 0.598, and at 400 labels 0.737 against 0.742, so it recovers all but a few thousandths of what the ceiling allows. The confidence gap reaches 0.605 and 0.758, and the learned rule 0.609 and 0.757: both sit above the cell ceiling, because they move individual cases rather than whole cells. These budgets are measured on 22 cells rather than 36, since a cell cannot supply 400 labels when its switch set is smaller.

![Figure 5](figures/fig5_risk_coverage.png)

**Figure 5.** Ranking cases and spending labels. (a) System error against the fraction of held-out cases routed to the second model, for three scores fitted on 25 labels per cell. The curves are almost indistinguishable, with areas under the risk-coverage curve of 0.523, 0.524 and 0.526: on this data the choice of score hardly matters once cases are ranked. (b) Realized gain against labels spent per cell, for the certified rule, the confidence gap, the learned rule and the cell-level ceiling. The certified rule starts below the ceiling and closes on it as labels arrive; the point estimates of the other two rules sit above the ceiling because they move individual cases rather than whole cells. The points at 200 and 400 labels are drawn with open markers and are not joined to the earlier ones: they use the 22 cells whose switch sets hold at least that many cases, against the 30 cells that can supply all three of the earlier budgets (32 cells have at least 25 switch-set cases).

### 6.8 Four cohorts from other modalities

The pathology data are one family of pairs. To see whether the estimator travels, we applied the same definitions to four further public cohorts from MedMNIST, each with a different modality and label count: BloodMNIST (blood smears, $K = 8$), DermaMNIST (dermoscopy, $K = 7$), OCTMNIST (retinal optical coherence tomography, $K = 4$) and OrganAMNIST (abdominal CT, $K = 11$). On each cohort we fitted four models on the official training split and scored them on the official test split, so no case is predicted by a model that saw it: a logistic regression and a random forest on 85 handcrafted descriptors, and a logistic regression and a one-hidden-layer network on 466 texture descriptors. The four models give twelve ordered pairs per cohort; a pair enters the cell set when its switch set holds at least 40 test cases.

| Cohort | Test cases | Classes | Cells | Accuracy range | 
| --- | --- | --- | --- | --- |
| BloodMNIST | 3421 | 8 | 10 | 0.763 to 0.909 |
| DermaMNIST | 2005 | 7 | 12 | 0.678 to 0.703 |
| OCTMNIST | 1000 | 4 | 12 | 0.417 to 0.636 |
| OrganAMNIST | 17778 | 11 | 11 | 0.551 to 0.880 |

Pooled over the four cohorts this gives 45 cells, and together with the 36 pathology cells 81 in total. The action mix is not the same across modalities. At $\tau = 0$ the rule deploys on 4 of the 45 new cells, rejects on 0 and sends 41 to audit, against 13 deploy, 7 reject and 16 audit on the pathology cells. The new intervals are much wider — median width 0.199 against 0.0187 — because the models differ far less in accuracy than the pathology encoders do, so the switch set is the only thing that moves and the counts carry little information about direction. This is the pattern Section 5.2 predicts: a pair whose error rates are close is not certifiable at these budgets, and the rule says so instead of guessing.

Two limits of this extension. In addition, the models here are classical classifiers on frozen descriptors, not foundation encoders, so the comparison is about the estimator rather than about model quality. And the cohorts are single-task, so every cell has the same label set and no patient-level split is available. We also tried to add a fifth pathology encoder, Phikon-v2, on the same three cohorts; a plain random forest on its frozen features reached accuracy 0.996, 0.985 and 0.987, close to perfect separation, which we read as overlap between its pretraining corpus and these cohorts. We therefore did not use it: a model that has effectively seen the evaluation images is not a fair partner in a routing pair.

What these four cohorts change is not the certificate but the question it is asked. Coverage is a property of the construction, so cells drawn from other modalities test whether the construction says anything useful outside the cohort it was built on. In the pathology cells the counts separate the two models often enough that thirteen clear a zero threshold. Here they mostly do not, and the rule sends 41 of 45 cells to audit. That is the behaviour the framework was built for: when the counts cannot carry a direction, the honest output is a request for labels rather than a decision. The cells also show the price of that honesty from the inside, with switch sets ranging from 47 to 7,843 cases and a median interval width of 0.199 against 0.0187 on the pathology cells; a pair of models that make almost the same mistakes produces wide intervals, and no amount of arithmetic on four counts makes them narrower.

![Figure 6](figures/fig6_cross_modality.png)

**Figure 6.** Where the rule can act, and where it cannot. (a) Identification intervals for the 45 cells built from BloodMNIST, DermaMNIST, OCTMNIST and OrganAMNIST, sorted by realized gain and coloured by the action taken at $\tau = 0$; the dark dots mark the realized gain. Most intervals cross zero, and the median width is 0.199. (b) Action mix at $\tau = 0$: the pathology cells split 13 deploy, 16 audit and 7 reject, whereas the four further cohorts send 41 of their 45 cells to audit, a share of 0.911; the 4 deployments are all in OrganAMNIST.

## 7. Discussion

### 7.1 The shared-error mass is operational

The shared error mass $q_{AB}$ is the bridge between the medical question and the identification theory. It caps the exclusive masses $a$ and $b$. When the errors are nested, the interval collapses to zero. When the shared mass is small, the interval can be wide enough to certify a gain. This is an operational statement about the joint error table. It is not a causal claim about image artifacts, labels, or biology. Read together with the non-identifiability theorem, the two results say what the paper has to offer: a ceiling on what any switch can gain, and a limit on what the counts alone can tell a team before it spends labels.

The ceiling is the statement we would put first, and its empirical reading is blunt. The median $q_{AB} / q_A$ is 0.455 and the maximum is 0.808, so in a typical cell about half of the first model's errors are also made by the second, and that half can never be turned into a gain. A deployer who assumes independent errors overestimates the repairable mass by exactly that share. This is why the identification question is not academic: the quantity that decides whether fusion can help is measured with four counts, not argued from architecture or from a diversity score.

### 7.2 What certification is and is not

Certification is a statement about the counts. It says that every full table consistent with the counts gives the same side of the threshold. It is not a confidence interval. The counts $q_A$, $q_B$, $q_{AB}$, and $D$ are treated as known. In practice, they are estimated. A finite-sample version would combine the identification interval with sampling uncertainty in the counts. Our L3 analysis is a first step: it samples labels on the switch set and reports coverage, but it does not put sampling error on the pairwise table.

Certification is not a guarantee of clinical benefit. The outcomes are model errors. A rule that reduces errors on a public benchmark may not reduce harm in a hospital. A clinical deployment needs external validation, prospective study, and a risk-benefit analysis.

Certification is not a claim that fusion is bad. It is a claim that a fusion gain must be identified before it is deployed. Pairs that deploy, reject, or audit are all legitimate outcomes; what separates them is what the evidence supports.

### 7.3 Limits and boundaries

First of all, the analysis has several limits. Second, the rule is fixed. We do not learn the rule from the data. Third, the estimator is binary. It records whether each model is right or wrong, so a nine-class problem is compressed into a two-by-two table. The shared-error mass $q_{AB}$ is the mass where both models are wrong; it does not describe which wrong class either model chooses, and a structured label or a confusion pattern between specific classes is not modelled. Fourth, the switch set is observed, but its definition is a choice, and a different rule defines a different switch set. Fifth, the confidence scores are not calibrated across models. Table 10 shows that the $\tau = 0.02$ policy is stable under percentile normalization, but a different switch set can change actions. A calibration study would make the raw comparison more defensible. The image collections are public benchmarks, and the 36 cells are not independent: the same two image collections and the same four feature sets are reused, and CRC-VAL-HE-7K appears twice, once at native resolution and once as PathMNIST renderings. The counts describe the pairs, not a population of hospitals.

The L3 intervals are discrete-aware, not normal, and their width follows a boundary rather than a preference. The normal form at the same nominal level covers 0.939, 0.947, 0.939, and 0.930 on the draws where it produces an interval, and 0.779, 0.857, 0.909, and 0.946 overall: it is too narrow even on those draws, and at small k it collapses to a point whenever the sample happens to be constant. The Clopper-Pearson form never collapses and holds coverage at every budget. In return it is wider than the best admissible procedure could be. The linear-program certificate of Section 4.2 gives a mean lower bound of 0.0181, 0.0127, and 0.0084 at 25, 50, and 100 labels, and the rule is 1.6, 1.5, and 1.5 times wider than that bound. The bound rises as the population grid is refined, so the factor is an upper end rather than a limit; the reading we defend is that the rule is within a factor of two of any procedure that holds coverage on the same populations. A conformal or exact bound on the identification interval itself, rather than on the switch-set mean, would be a natural extension. The pair-selection experiment draws 400 times per setting from a pool of 33 candidate pairs; the case-selection experiment draws 200 times per cell over 33 cells. The coverage numbers have wide uncertainty. We report the pattern, not a precise estimate.

The identification step treats the pairwise table as known, and the resampling above is the finite-sample check on the decisions. That check resamples patches, which treats patches from one slide as independent. The sealed prediction caches carry no slide or patient identifier, so a cluster bootstrap over slides cannot be run on these data. The design effect measured on the coverage side is 2.451 at the 50-label budget and 3.039 at the 100-label budget, so the true spread of the two endpoints is larger than the numbers above and the flip rates are lower bounds. A full treatment would estimate $q_A$, $q_B$, $q_{AB}$, and $D$ on patient-disjoint validation sets.

What the method spends is labels. It needs no retraining and no access to model internals, and the arithmetic reduces to counts and a few binomial bounds, so the quantity a deployment budget has to cover is the audit, not the computation. The audit is also where review is priced. The rule decides how many cases need a label, and the deploy branch is a statement that the gain clears the threshold on this switch set.

### 7.4 Deployment guidance

The results give a short checklist. Report the interval, not only the point estimate. State the threshold. Use audit when the interval crosses. Budget labels and check coverage under the exact rule that will be used at deployment, not under a normal approximation of it. Selecting the pair cost labels rather than coverage in these data, while selecting the cases by confidence gap broke the normal rule; pre-register the rule and the strata, and do not read a narrow interval from a selected sample as precision. Report refuted assumptions. Describe the interval as a statement about the gain of a rule over a switch set, not as a per-case error locator.

If the audit is too expensive, the deployer can lower the threshold or accept a wider interval. The method makes the trade-off explicit. It does not hide the cost of labels or the cost of a wrong deployment.

### 7.5 Relation to the literature and future work

The work sits between ensemble diversity, partial identification, and risk certification. Ensemble diversity describes the full table. Partial identification gives bounds from marginal information. Risk certification gives distribution-free guarantees under exchangeability. We use the first as a diagnostic, the second as the identification tool, and the third as a deployment logic.

Future work has four directions. First, extend the binary estimator to the multi-class confusion structure and to structured labels; we treat every error as one event. Second, learn the routing rule while keeping the certification honest. Third, study sequential audits, where labels are spent one batch at a time. Fourth, test the method on clinical data with patient outcomes.

## 8. Conclusion

Two models can look complementary and still share a large error mass. The pairwise error table does not identify the gain of a fixed routing rule. We derived the narrowest identification interval, showed how the shared mass caps the repairable mass, separated observation from assumption in the two dimensions of evidence, and turned the interval into deploy, reject, and audit decisions. On 36 medical model pairs, the rule certifies some gains, rejects some losses, and sends the rest to audit. A deployment decision should therefore rest on the interval, not on the promise of complementarity.

## Methods

### Data and predictions

We use two public tissue collections under three settings: NCT-CRC-9k (9,000 patches) and CRC-VAL-HE-7K (7,180 patches), the latter at native resolution and as the PathMNIST-7k 28-pixel rendering (7,180 patches). The colorectal collections follow the NCT-CRC-HE-100K collection [20]. PathMNIST is part of MedMNIST v2, whose test split for PathMNIST is the CRC-VAL-HE-7K collection [30]; we treat the two renderings as one image collection with two views.

The four feature sets are a 110-dimensional handcrafted reference (physics), ResNet18 [17], CTransPath [29], and Phikon [11]. For each setting, a RandomForest (500 trees, seed 42) produces one prediction and one confidence per case. Here the confidence is the maximum predicted class probability. We build the feature caches from public checkpoints. Their versions and preprocessing are part of the project record. We train no deep network for this paper, and none for the physics features.

The forest is trained per fold in the canonical orientation of the prediction caches. For each of the five stratified folds, one forest is trained on that fold's cases and applied to the complementary four folds, with later folds overwriting earlier predictions. Every case is thus scored by a forest that never saw its label, and by a forest trained on one fifth of the cases. This is not the standard out-of-fold orientation, in which a case is scored by a forest trained on the other four folds; Section 6.1 reports the difference in accuracy between the two orientations.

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

The rule is discrete-aware. Write $a_+$ and $a_-$ for the number of drawn cases with $z = +1$ and $z = -1$, let $k_eff = min(k, m)$, and let $\alpha$ be the error budget; we use $\alpha = 0.05$ throughout. A Clopper–Pearson one-sided bound [07] at level $\alpha/4$ on the probability of a $+1$ case is $[cp_lo(a_+, k_eff, \alpha/4), 1]$ and on the probability of a $-1$ case is $[0, cp_hi(a_-, k_eff, \alpha/4)]$, because the difference of two such bounds spends four one-sided budgets and they must add to $\alpha$. Subtracting the second from the first gives the lower endpoint

$$ \Delta_lo = D \times [cp_lo(a_+, k_eff, \alpha/4) - cp_hi(a_-, k_eff, \alpha/4)], (14) $$

and the upper endpoint is the same expression with the two arms exchanged. The difference of two such bounds involves four one-sided statements: two arms and two endpoints. Each is computed at level $\alpha/4$, so the four error budgets add to $\alpha$ in the Bonferroni sense [03]. The interval then covers $\Delta$ with probability at least $1 - \alpha$, and each single direction of the decision rule is covered with at least $1 - \alpha/2$. We use $\alpha = 0.05$, hence a tail budget of 0.0125. At the boundary counts the printed formula is undefined, and we use the conventions $cp_{lo}(0, k, \cdot) = 0$ and $cp_{hi}(k, k, \cdot) = 1$. Both are the standard limiting values, and both are what the code returns. Because the endpoints depend on counts rather than on the sample variance, the interval does not collapse on a constant sample the way a variance-based rule does. When the budget reaches the size of the change set every case is labelled, the population mean of $z$ is known, and the certificate is the exact point $\Delta$. Elsewhere no finite-population correction is applied: the with-replacement bound is already conservative, and dropping the correction keeps it so.

The normal form we report against in Section 4.2 and Section 5.4 is the one the discrete rule replaces: its standard error is $sd(z) / \sqrt{k_eff} \times \sqrt{1 - k_eff / m}$, and it is used with $z = 1.96$ at the 95% level. On these cells it collapses to a point whenever the drawn $z$ values are identical and the sample is incomplete; that is the failure the discrete rule removes. We repeat the draw 400 times per cell in the ladder experiment and 200 times per cell in the comparison of sampling designs in Section 5.4. Coverage is the fraction of draws in which the interval contains the realized gain $D \times mean(z)$ over all cases in $C$, for the fixed finite cohort. It is a finite-population design coverage, not a guarantee for new patients. We also report the false-deploy rate (deploy when the true gain is below $\tau$) and the false-reject rate (reject when the true gain is at or above $\tau$).

The bootstrap arm resamples the $k$ labels with replacement, takes the 2.5 and 97.5 percentiles of the resampled means [10], multiplies the half-width by the finite-population correction, and centres the result on the sample mean. It is therefore a percentile half-width with a finite-population correction, not a percentile interval. One arm, top-gap, orders the switch set by the confidence gap $|conf_B - conf_A|$ and draws the $k$ cases with the largest gap. The stratified arm allocates labels proportionally across two halves of the same ordering. The uniform arm draws at random.

### Selection and sampling designs

Two experiments are reported in Section 5.4. The pair-selection experiment (panel A) draws 400 times per setting from a pool of 33 candidate pairs, at $k = 25, 50, 100$. The candidates are the ordered pairs within a setting; after the filter of at least 40 switch-set cases, 9 pairs are usable in CRC-VAL-HE-7K and 12 in each of the other two settings. In the pre-registered arm the pair is fixed before any label is drawn: we take the pair with the largest lower endpoint in the zero-label table, which is physics-to-phikon in all three settings, and spend labels only on the audit. In the same-label arm we draw $k$ labels, estimate the gain of every candidate pair on those labels, select the best one, and certify it on the same labels. In the split arm we draw $k$ labels for selection and a fresh $k$ labels for certification of the selected pair. Label cost counts every label spent per decision, including the labels used for selection. For the same-label arm we also record the selected pair, its estimated gain, and whether it is the truly best pair. Coverage is reported over the certified interval of the pair selected in each draw, so a draw can contribute a different pair in the two label-using arms.

Panel A uses the discrete-aware rule of this section. The case-selection experiment (panel B) uses the same 33 cells, a fixed pair per cell, and 200 draws per cell. It compares four designs. The first is uniform sampling without replacement. The second allocates in proportion across two strata of the confidence gap. The third is adaptive two-phase allocation: half the budget at random, then the better stratum, with both stages pooled into one estimate and one interval. The last is the top-gap sample. Panel B holds the interval rule at the normal form so that the four designs are compared under one rule; a discrete-aware version of the largest-gap arm is the fourth row of panel A.

Neither experiment varies the switch-set rule, and the two panels condition on different sets of cells, so their coverage levels are not comparable.

### Software and reproducibility

The analysis uses Python 3.13.6, NumPy 2.3.3, and SciPy 1.16.2. The scripts are in the project repository. Each result file used in this paper has a SHA-256 seal and an Ed25519-signed receipt in the local provenance ledger. The receipts record the command, the script, the input and output hashes, the exit code, and the stdout. The numbers in the tables and figures come from those result files. The confidence-sensitivity check is `04_theory_advance/conf_sensitivity.py` with receipt `run_1ad1ee6f658c` and output `results_conf_sensitivity.json`.

### Ethics

The study is a secondary analysis of public, de-identified benchmark data released for research use. The tissue collections were assembled, annotated, and released by their original authors; we did not collect images, and we had no access to patient identifiers or clinical records. No ethics approval is required for a re-analysis of public data, and none was obtained for this work.

## Appendix A. Proof of Theorem 1

Let the eight cells be as in Table 1. The observed values are $D$, $q_A$, $q_B$, and $q_{AB}$. A compatible law is a nonnegative table with

$$ D = s_01 + s_10 + s_11, q_A = s_10 + s_11 + t_10 + t_11, q_B = s_01 + s_11 + t_01 + t_11, q_{AB} = s_11 + t_11. (15) $$

The outside cells are determined by the inside cells:

$$ t_10 = a - s_10, t_01 = b - s_01, t_11 = q_{AB} - s_11, t_00 = 1 - q_A - q_B + q_{AB}. (16) $$

The last term is nonnegative because $q_A + q_B - q_{AB} \le 1$. Therefore, the compatible laws are exactly the nonnegative tables with

$$ 0 \le s_10 \le a, 0 \le s_01 \le b, 0 \le s_11 \le q_{AB}, s_10 + s_01 + s_11 = D. (17) $$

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

**Author contributions.** Xiaoan Liu: theoretical derivation, formal analysis, software, experiments, drafting the manuscript. Yuemin Xu: supervision, oversight of the study as a whole, critical revision and editing. Both authors read and approved the final manuscript.

**Use of AI tools.** Two language-model assistants were used in the preparation of this work, and neither is an author. DeepSeek-V4.1-Flash was used to write analysis scripts that check whether every number in the manuscript matches the recorded computational output, to polish the prose, and to check English grammar and word choice. ChatGPT 6 Astra was used to check whether the derivations in the paper are consistent with the code that produces the results. No text and no result was accepted without review: each number in the paper is bound to a signed receipt in the project ledger, a script re-checks every binding before each rebuild of the document, and the authors take full responsibility for the content.

**Materials.** The prediction caches, analysis scripts, figure scripts, and sealed result files are archived at the repository and DOI given under Data and Code Availability. The provenance ledger records, for each result file, the command, the script digest, the input and output digests, and a signature.


## Data and Code Availability

Code, the three prediction caches, and every result file used in this paper are archived at https://github.com/starlight334/routing-gain-certification and deposited with a persistent identifier at Zenodo (DOI 10.5281/zenodo.24599058); the preprint itself is archived at https://doi.org/10.5281/zenodo.24620679. The repository holds the analysis scripts, the figure scripts, the sealed result files, and a manifest giving the SHA-256 of every file, so that any printed number can be traced to the file that produced it. It does not redistribute the source images: the three tissue collections are public benchmarks with their own terms. Feature caches are not included, because they can be rebuilt from the images with the scripts provided. A provenance ledger records, for each result file, the command, the script digest, the input and output digests, and a signature. We provide the full 36-cell table as a supplementary file, and the confidence-definition sensitivity results are in `results_conf_sensitivity.json`.

## References

[01] Angelopoulos, A. N., and Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511. DOI: 10.48550/arXiv.2107.07511.

[02] Blum, A., and Mitchell, T. (1998). Combining labeled and unlabeled data with co-training. In Proceedings of the Eleventh Annual Conference on Computational Learning Theory, pages 92–100. DOI: 10.1145/279943.279962.

[03] Bonferroni, C. E. (1936). Teoria statistica delle classi e calcolo delle probabilità. Pubblicazioni del R. Istituto Superiore di Scienze Economiche e Commerciali di Firenze, 8, 3–62.

[04] Boros, E., and Prékopa, A. (1989). Closed form two-sided bounds for probabilities that at least r and exactly r out of n events occur. Mathematics of Operations Research, 14(2), 317–342. DOI: 10.1287/moor.14.2.317.

[05] Breiman, L. (1996). Bagging predictors. Machine Learning, 24(2), 123–140. DOI: 10.1007/BF00058655.

[06] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. DOI: 10.1023/A:1010933404324.

[07] Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika, 26(4), 404–413. DOI: 10.1093/biomet/26.4.404.

[08] Dietterich, T. G. (2000). Ensemble methods in machine learning. In Multiple Classifier Systems, pages 1–15. DOI: 10.1007/3-540-45014-9_1.

[09] Dobra, A., and Fienberg, S. E. (2000). Bounds for cell entries in contingency tables given marginal totals and decomposable graphs. Proceedings of the National Academy of Sciences, 97(22), 11885–11892. DOI: 10.1073/pnas.97.22.11885.

[10] Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall. DOI: 10.1007/978-1-4899-4541-9.

[11] Filiot, A., et al. (2023). Scaling self-supervised learning for histopathology with masked image modeling. medRxiv preprint 2023.07.21.23292757. DOI: 10.1101/2023.07.21.23292757.

[12] Fréchet, M. (1951). Sur les tableaux de corrélation dont les marges sont données. Annales de l'Université de Lyon, Section A, 3e série, 14, 53–77.

[13] Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. In Proceedings of the 34th International Conference on Machine Learning, pages 1321–1330.

[14] Hailperin, T. (1965). Best possible inequalities for the probability of a logical function of events. American Mathematical Monthly, 72(4), 343–359. DOI: 10.1080/00029890.1965.11970533.

[15] Hájek, J. (1971). Comment on "An essay on the logical foundations of survey sampling" by D. Basu. In V. P. Godambe and D. A. Sprott (eds.), Foundations of Statistical Inference, Holt, Rinehart and Winston, 236.

[16] Hartley, H. O., and Rao, J. N. K. (1962). Sampling with unequal probabilities and without replacement. Annals of Mathematical Statistics, 33(2), 350–374. DOI: 10.1214/aoms/1177704564.

[17] He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 770–778. DOI: 10.1109/CVPR.2016.90.

[18] Jacobs, R. A., Jordan, M. I., Nowlan, S. J., and Hinton, G. E. (1991). Adaptive mixtures of local experts. Neural Computation, 3(1), 79–87. DOI: 10.1162/neco.1991.3.1.79.

[19] Jordan, M. I., and Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. Neural Computation, 6(2), 181–214. DOI: 10.1162/neco.1994.6.2.181.

[20] Kather, J. N., et al. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. PLoS Medicine, 16(1), e1002730. DOI: 10.1371/journal.pmed.1002730.

[21] Kuncheva, L. I., and Whitaker, C. J. (2003). Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy. Machine Learning, 51(2), 181–207. DOI: 10.1023/A:1022859003006.

[22] Lakshminarayanan, B., Pritzel, A., and Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. In Advances in Neural Information Processing Systems, pages 6402–6413.

[23] Madras, D., Pitassi, T., and Zemel, R. (2018). Predict responsibly: Improving fairness and accuracy by learning to defer. In Advances in Neural Information Processing Systems, pages 6147–6157.

[24] Manski, C. F. (2003). Partial Identification of Probability Distributions. Springer.

[25] Mozannar, H., and Sontag, D. (2020). Consistent estimators for learning to defer to an expert. In Proceedings of the 37th International Conference on Machine Learning, pages 7076–7087.

[26] Nigam, K., and Ghani, R. (2000). Analyzing the effectiveness and applicability of co-training. In Proceedings of the Ninth International Conference on Information and Knowledge Management, pages 86–93. DOI: 10.1145/354756.354805.

[27] Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. In Advances in Neural Information Processing Systems, pages 13969–13980.

[28] Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer. DOI: 10.1007/b106715.

[29] Wang, X., et al. (2022). Transformer-based unsupervised contrastive learning for histopathological image classification. Medical Image Analysis, 81, 102559. DOI: 10.1016/j.media.2022.102559.

[30] Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 10, 41. DOI: 10.1038/s41597-022-01721-8.
