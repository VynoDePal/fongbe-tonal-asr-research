# Deep Research Report: Low-Resource Tonal ASR for Fongbe (Benin)
## Strategy Memo for a Competition Decision-Maker

---

## Executive Summary

Your current system (w2v-BERT 2.0 + character CTC + 5-gram KenLM, with Whisper-medium N-best rescoring) is on a sound architectural path, but a substantial oracle-to-top-1 gap and residual single-syllable tone confusions indicate that the dominant remaining error source is **linguistic/tonal disambiguation**, not acoustic coverage. The evidence across 36 sources points to five actionable levers, ranked by expected gain and feasibility under your 1-thread CPU / ≤1 GB / competition-data-only constraints:

1. **MBR-CER decoding with a text-only bidirectional LM** (RoBERTa-PLL or distilled mini-BERT rescorer trained with MWER): ~9% relative WER reduction documented on CTC systems, feasible within weight budget.
2. **Auxiliary tone-unit CTC head on an intermediate encoder layer** (joint training, frozen at inference): ~5–8% relative CER reduction, zero inference overhead, directly targets tone confusions.
3. **Discriminative MWER-trained mini-BERT rescorer** (distilled from larger teacher, 5–17M parameters): up to 7% relative WER gain over non-discriminative BERT baseline, closes ~62–100% of teacher gap.
4. **Audio-attention rescorer using intermediate encoder layers** (not final-layer frozen): up to 7–8% WERR over n-gram baseline when unfrozen encoder layers are used as audio context.
5. **Hybrid CTC/attention joint training** with unfrozen encoder (U2++ style): ~5–10% relative CER reduction over CTC-only, but requires retraining and careful convergence management.

The most dangerous risk in your current setup is that your frozen-encoder attention decoder **inherits CTC encoder errors** precisely because it cannot correct them without independent audio access — confirming that the rescorer must either (a) be trained jointly with an unfrozen encoder, or (b) use a genuinely independent audio pathway (Whisper). The solution space is rich; the report below provides the evidence base and cited numbers for each direction.

---

## 1. Hybrid CTC/Attention Joint Training vs. CTC + N-gram

### 1.1 The Core Architecture Question

Your observation that the frozen 4×256 attention decoder adds nothing is consistent with a well-documented phenomenon: **two-pass rescoring effectiveness is bounded by the first pass**, because the second pass cannot recover a hypothesis absent from the N-best list [1]. When the attention decoder is attached to a frozen CTC encoder and trained only in a second pass, it has no independent information — it can only re-rank what CTC already proposed using representations that CTC already determined.

The fix documented in the literature is **joint training** (hybrid CTC/attention), where the shared encoder is updated simultaneously by both CTC loss and attention decoder loss. This regularizes the encoder: CTC prevents the attention decoder from over-fitting to sequential dependencies, while the attention decoder mitigates CTC's conditional independence assumption [1]. The WeNet U2 paper documents this gives a 5.03% relative CER reduction on AISHELL-1 (150h, comparable scale to your 138h) versus a standard transformer, and their attention_rescoring mode achieves 5.30% CER versus 5.91% for CTC prefix beam search alone [2].

U2++ adds a right-to-left decoder to U2, trained jointly with CTC + L2R AED + R2L AED losses, and achieves a consistent **5–10% relative CER reduction** over U2 [3]. On AISHELL-1 with Conformer: CTC prefix beam search gives 5.19% CER, attention rescoring (combining both directions) gives 4.63% — a 10.8% relative reduction. Crucially, U2++ rescoring mode outperforms autoregressive beam search even with a single decoder [3]. The bidirectional score combination is particularly useful: even a single R2L decoder outperforms U2 with six L2R decoder layers [3].

### 1.2 Low-Resource Evidence

The evidence for low-resource settings is more limited but directionally consistent. For Irish ASR (~200h aligned data), hybrid CTC/Attention with intermediate CTC gave 15.7% WER on E-branchformer Large versus a CTC-only Conformer at 18.9% WER — roughly **17% relative reduction** — though the TDNN-HMM baseline (13.2%) still outperformed the E2E model, suggesting the gains are real but may not close the gap to pipeline systems [31]. Adding LM shallow fusion with a transformer LM further reduced Irish WER from 15.7% to 13.5% [31].

For Southern Bantu languages (comparable low-resource regime), W2V-BERT with tone conditioning reached 23.81% average WER versus 25.65% for W2V-BERT Multilingual baseline, a 7.2% relative gain [11]. However, this paper used greedy decoding without CTC+n-gram, so the comparison base differs from yours.

**Key caution:** The improvement from joint training requires **unfreezing the encoder**. The literature consistently shows that joint training via a shared encoder — where both CTC and attention losses update the encoder weights — is what drives the gain [1][2][3]. A frozen-encoder attention decoder is architecturally unable to access this benefit. Joint training with the 4×256 decoder you already have, but with the encoder unfrozen, is the minimum viable experiment.

### 1.3 Multi-decoder Approaches

The 4D model (CTC + RNN-T + attention + Mask-CTC) shows that jointly training multiple decoders sharing one encoder outperforms any single-decoder variant [1]. The joint beam search over CTC + RNN-T + attention outperforms CTC/attention decoding alone [1]. However, the Mask-CTC decoder cannot participate in beam search (it predicts sequences in parallel, not autoregressively) [1], and RNN-T adds inference complexity and weight budget pressure. Under your ≤1 GB constraint, U2++ (CTC + L2R + R2L attention) is a more tractable target than 4D.

---

## 2. Intermediate Encoder Layers and Multi-Layer Feature Fusion

### 2.1 Why Intermediate Layers Carry Complementary Information

The key theoretical argument, supported by multiple empirical papers, is that **different linguistic abstractions peak at different encoder depths**. Phonetic modeling peaks in middle encoder layers, while linguistic/semantic modeling strengthens with depth [13][21]. This means the final CTC layer, which is already maximally committed to the CTC output, is suboptimal for capturing lower-level phonetic contrasts — including, critically, tone-relevant pitch patterns.

The most direct evidence: attaching an auxiliary CTC loss for phoneme units at the **6th layer** of a 12-layer Conformer (not the last layer) reduces first-pass WER by 3.3%/5.4% relative on LibriSpeech test-clean/test-other, **without any extra parameters or second-pass rescoring** [13][21]. Character-level auxiliary CTC at the 7th layer gives a larger gain: 7.1%/6.4% relative [21]. Crucially, attaching the auxiliary CTC to the **last encoder layer hurts WER** — the final layer's representations are already committed to the main CTC target and adding pressure from a secondary objective degrades them [13][21].

For Mandarin (a tonal language), auxiliary Pinyin CTC joint training peaks at layer 5 (phonetic), while structural Wubi keystroke representations peak at layer 9 (more linguistic), with 5.4–8.0% relative CER reduction from Pinyin [13]. This directly maps to your situation: for Fongbe with tone diacritics as CTC targets, an auxiliary head representing tone-stripped syllables (phonological base forms) at an intermediate layer — analogous to the TABR approach — could provide complementary signal.

### 2.2 TABR: The Closest Analogue to Your Problem

The TABR paper is the most directly relevant work for your tone confusion problem [26]. Applied to Tujia (another small-corpus tonal language, 2.485h), TABR:
- Adds an **auxiliary tone CTC head** to a shared XLS-R encoder
- Uses tone-stripped base-syllable N-best rescoring at inference
- Reduces syllable error rate from 33.53% → 30.89% (7.9% relative) and Pinyin CER from 17.34% → 15.54% (10.4% relative) [26]

The auxiliary tone head is **not used at decoding time** — it only acts as a training regularizer. This is architecturally attractive for your deployment constraint: zero inference overhead. The tone CTC head at training time forces intermediate encoder layers to represent tone-relevant features explicitly, which then propagate to improve the main (tone-marked character) CTC output.

Adaptation to Fongbe: your character CTC already includes tone diacritics. You could add an auxiliary CTC head on a middle encoder layer (try layers 8–12 of your w2v-BERT 2.0 encoder, since SSL encoders tend to push linguistic features deeper) predicting tone-stripped base syllables, trained jointly. This costs zero at inference and directly targets single-syllable tone confusions.

### 2.3 Intermediate CTC as Regularization (InterCTC)

The intermediate CTC regularization paper [32] shows gains across all tested transformer depths and corpora (WSJ 81h, TED-LIUM2 207h, AISHELL-1 170h), with the best results when combining intermediate CTC loss with stochastic depth. On WSJ: WER 9.9% (eval92) with intermediate CTC + stochastic depth versus higher without. For Mask-CTC, intermediate CTC improved CTC prediction WER from 13.5% to 11.6% [32]. The method requires only small code modification and no inference overhead [32].

In the multilingual FLEURS setting, self-conditioned CTC (SC-CTC) — where intermediate CTC predictions are fed back as conditioning — reduced CER from 13.9 to 13.7 on 102 languages, and explicit LID conditioning via intermediate CTC achieved 13.4 CER [33]. These are modest relative gains (1.4–3.6%) but systematic and free at inference.

**Audio-attention model using intermediate layers** [34]: An attention-based discriminative LM that attends to the first-pass acoustic model's **intermediate-layer embeddings** (rather than training a separate raw-audio encoder) achieved 7.3–8.0% WERR over a 4-gram KN baseline, with only 5M tokens of audio-paired data [34]. The critical design choice: the audio context is taken from intermediate layers (the first affine or first LSTM layer of the LM), not the final layer. The final LSTM layer degraded to 6.1% WERR versus 7.3% for the first affine layer [34]. This directly explains why your frozen-encoder attention decoder fails: it uses only final-layer representations, which are already acoustically exhausted for ranking purposes.

---

## 3. Lightweight Complementary Rescorers

### 3.1 Text-Only LM Rescoring: MBR-CER with Bidirectional LM

The strongest documented result for text-only rescoring of CTC N-best lists is **MBR-CER decoding with a RoBERTa pseudo-log-likelihood (PLL) posterior**: 5.42% WER on LibriSpeech test-other versus 5.96% greedy — **9.0% relative reduction**, statistically significant across 11 of 13 tested conditions without any retuning [25][29]. This works because:

1. CTC's internal ranking quality degrades severely as N grows: Spearman ρ between CTC score and per-utterance WER falls from 0.574 at N=4 to 0.270 at N=128 — a 53% loss [14][25]
2. RoBERTa-PLL degrades only ~21% over the same N range [29]
3. The bottleneck is **linguistic**, not acoustic — the oracle gap is recoverable with a text LM [29]

For your situation (beam=16 with large oracle-to-top-1 gap), the linguistic bottleneck interpretation predicts that a good text LM rescorer should give substantial gains. The question is whether a Fongbe-specific LM can be trained on competition data only — with 138h at ~150 words/min that is roughly 1.2M words of transcribed text, modest but potentially sufficient for a small n-gram or small BERT-style LM.

**BERT PLL rescoring** outperforms GPT-2 log-likelihood rescoring by ~16.9% relative improvement over first-pass, attributable to bidirectional encoding [5]. MWER fine-tuning of BERT gives an additional 8.49% relative [5]. The bidirectionality advantage grows with discriminative training: the GPT-2 vs BERT gap grows from 1.26% to 4.01% after MWER fine-tuning [5].

### 3.2 RescoreBERT: Discriminative MWER Rescoring

RescoreBERT (BERT fine-tuned with MWER loss, using CLS embedding + feed-forward) gives **6.6%/3.4% relative WER reduction** on LibriSpeech clean/other over a non-discriminative BERT baseline [27]. Critical findings:

- MWER training **alone without MLM distillation pretraining** degrades performance (3.2%/1.2% relative WER increase) — you must maintain the LM pretraining objective alongside MWER [27]
- The combined MD-MWER/MD-MWED approach (MLM distillation pretraining + discriminative fine-tuning) gives 5.3%/1.7% relative improvement [27]
- A 5M-parameter distilled BERT outperforms a 4M-parameter LSTM rescorer in both WER and latency [27]
- PLL computation is expensive; distilling it into a CLS-based sentence score reduces computation [27]

**Key constraint for Fongbe**: pretraining a Fongbe BERT from scratch on 138h of transcripts is likely insufficient. The practical path is:
(a) Use the 1.2M words of transcribed Fongbe text to fine-tune a multilingual BERT on Fongbe-domain text with MLM objective, then discriminatively fine-tune with MWER on your N-best lists
(b) Or train a small character-level BERT from scratch — feasible at 5M parameters with limited data

### 3.3 Distillation from Whisper into a Small Rescorer

Since Whisper-medium fine-tuned on your data already gives a significant gain from audio-conditioned scoring, the natural question is whether you can distill this capability into a smaller on-CPU model. The distillation paper [4] shows:

- A **5M-parameter student** (4 layers, hidden 320, 16 heads) trained by distilling from a 170M BERT teacher with cross-entropy over N-best posteriors + oracle correction + MSE losses closes the teacher-student WER gap by **62–100%** [4]
- The best distilled student improved WER by up to **7% relative** over an MWER-trained 5M baseline [4]
- Domain adaptation before distillation is preferred over MWER pretraining [4]
- Distillation can use text-only data (no audio needed during distillation), which fits your competition-data constraint [4]

Practical path for your system: use Whisper-medium's teacher-forced N-best scores as soft labels to train a 5–17M parameter student rescorer. The student operates on text N-best lists at inference (no audio needed), keeping it within the 1 GB weight budget and low-latency requirement.

**Important caveat from the oracle gap paper**: MWER training on a near-converged CTC checkpoint can **collapse** if the training oracle gap is near zero (the paper documents +6.18 to +8.90 pp WER degradation) [25][29]. This happened in their setting because the CR-CTC checkpoint was extremely well-trained. Your CTC has a substantial oracle gap (oracle@16 >> top-1), so MWER training should be safe — but monitor carefully and validate that the training oracle gap remains meaningfully above zero.

### 3.4 Audio-Conditioned Rescorers

Your observation that Whisper-medium rescoring gains come from **audio-conditioned scoring** (not just text LM) is confirmed by the broader literature. The audio-attention discriminative LM paper [34] shows that attending to first-pass acoustic model intermediate embeddings gives 7.3–8.0% WERR — substantially more than text-only cross-entropy LMs (1.9% WERR) or MWER without audio (3.6%) [34]. The audio conditioning provides information the text LM cannot recover.

For large-scale audio-conditioned rescoring: a 330M speech-text LLM gives up to **15% relative improvement** over text-only LLM on Whisper first-pass hypotheses [15], and 7B model with MWER achieves 18% relative improvement on LibriSpeech test-clean [15]. These are far beyond your weight budget, but they establish the ceiling of what audio conditioning can provide — validating that your Whisper rescorer's gain is a real signal worth preserving.

**Cantonese analogy**: The CantoASR system, which uses audio-conditioned Qwen2-Audio-7B to correct Whisper N-best hypotheses for another tonal language (Cantonese), achieves overall CER 11.19 versus 14.5 for the best baseline — a ~22% relative gain [35]. Text-only LLM correctors (GPT-4o: 27.3 CER) are far worse. F0-linked prosodic descriptors for tone-aware correction gave further gains [35]. The audio conditioning is essential for tonal disambiguation that text statistics alone cannot resolve.

**Practical lightweight audio-conditioned rescorer**: The key insight from [34] is that attending to **intermediate encoder layers of the existing acoustic model** (not training a separate raw-audio encoder) is more data-efficient and gives comparable or better results than a full audio encoder. This means your frozen-encoder attention decoder's failure might be fixable by: (a) using intermediate encoder layer activations (not just final layer), and (b) jointly training the encoder.

### 3.5 Transformer N-Best Rescorers (Text-Only, System-Aware)

The TRA (Transformer Rescore Attention) model — a 4-layer encoder, 1-layer decoder, 25M parameters + 1M attention — achieves **8.6% relative WER reduction** on the music sub-collection and 5.3–6.7% relative improvement over a 4-gram Katz LM on voice-assistant queries [20]. The key advantage over an independent LM: it is trained on the target ASR system's own N-best lists, so it learns system-specific error patterns [6][20].

Under your competition-data constraint, training a TRA-style rescorer on your CTC system's N-best lists is feasible. At 25M parameters and operating on text N-best lists at inference, it fits within the weight budget (though leaves limited room for the acoustic model). The latency is dominated by the beam-search first pass, not the rescorer.

### 3.6 What Does NOT Work Well

- **CTC-internal scoring strategies** (MBR with CTC posteriors, MC-dropout, contrastive decoding, shallow fusion with just CTC scores, trained encoder value head): none produce statistically significant WER improvement over greedy decoding at N=16 [14][25][29]. Do not invest time in these.
- **MWER training on near-converged CTC** without a meaningful oracle gap: collapses [25][29]
- **Combining phoneme + character auxiliary CTC** at the same layer: no further improvement, the information overlaps [13]

---

## 4. Tone-Specific Methods for Tonal-Language ASR

### 4.1 The Core Problem: Tone Information in SSL Representations

For Fongbe — a Gbe language with complex tonal distinctions where a single wrong tone mark changes word meaning [28] — the central challenge confirmed across the literature is that **standard SSL representations do not reliably encode tone**. Specifically:

- Discrete symbols from k-means clustering of HuBERT, MandarinHuBERT, or XLS-R latents lose **substantial tone information**, even for language-specialised models [30]
- In tone classification tasks, F1 drops sharply from continuous latents to discrete symbols for both Mandarin and Yoruba [30]
- Language-specialised SSL models offer only **modest gains** over English-only HuBERT for tone distinction [30]
- ASR fine-tuning **reduces** tone encoding in SSL models pre-trained on non-tonal languages [7]

This is why your w2v-BERT 2.0 (pre-trained largely on non-tonal languages) may systematically lose tone-relevant pitch information during fine-tuning — the fine-tuning pushes representations toward the acoustic model's target, which can erase the residual tone signal.

Critically: "the solution to using discrete symbols for tone languages lies not in training the SSL model with language-specific data, but rather in improving the discretization method" [30]. This motivates tone-aware objectives during fine-tuning.

### 4.2 Pitch/F0 Features

The classical approach is appending explicit F0 features to spectral features (FBANK). For Chinese ASR, tone-marked vowels with F0 appended to 80-dim FBANK is a standard approach [9]. WeNet's 15,000h Mandarin model adds 3-dimensional pitch features to 80-dim FBANK [2].

For Fongbe, the Bantu tone paper [11] provides the most practical recipe: F0 extraction with Parselmouth at 10ms intervals using a 75–500Hz pitch range, computing transition rate, unique tone count, tone cluster count, F0 standard deviation and range, then binning into 5 tone levels (High-High, High, Mid, Low, Low-Low) with thresholds at 2 and 6 semitones [11]. These features fed into lightweight gated bottleneck adapters (2.1M parameters, 0.3% of model) improved W2V-BERT WER from 25.65% to 23.81% (7.2% relative) on Southern Bantu languages [11].

**Direct pitch augmentation** is straightforward: append 3-dimensional interpolated F0 (normalized per speaker) to your existing filterbank features before the w2v-BERT encoder. This requires no architectural change and targets the most direct cue for tone. The computational cost is minimal (Parselmouth/pyin-based F0 extraction is fast on CPU).

### 4.3 Tone-Aware Units

**ToneUnit** [8]: A framework where tone-labeled phone sequences serve as CTC supervision during fine-tuning of an SSL encoder with a quantizer (using FSQ rather than k-means), forcing the quantizer to generate tone-aware discrete units. With 1 hour of tone-labeled data, ToneUnit achieves acceptable Mandarin speech synthesis intelligibility (CER 15.00%), and 10 hours matches the full 150h result (CER 13.03%) [8]. The key: FSQ achieves 100% codebook usage without auxiliary losses, avoiding codebook collapse [8].

For ASR (rather than synthesis), the same principle applies: if the discretization preserves tone, the downstream CTC model benefits. However, ToneUnit was developed for synthesis and you would need to adapt it for ASR.

**Latent Softmax** [9]: A CTC-compatible output layer that models tone-marked vowels as subclasses of base-vowel major classes, with consonants as singletons. This enables data sharing between tonal and non-tonal languages in multilingual phoneme-based ASR and reduces phoneme error rates by 8.4% on AISHELL-1, 17.5%/12.6% on LibriSpeech clean/other [9]. For Fongbe, your character CTC already treats tone diacritics as separate characters (e.g., "o", "ó", "ò", "ô" as distinct symbols). Latent Softmax would instead model them as subclasses of "o", potentially improving data efficiency by sharing base-character statistics.

**TABR** [26]: As detailed in Section 2.2, the most directly relevant tone-specific method. The auxiliary tone head on an intermediate encoder layer, with base-syllable N-best rescoring, gives 7.9–10.4% relative error reduction on Tujia with ~2.5h of data. The architectural pattern is: (a) during training, intermediate encoder layer → auxiliary tone CTC head (tone labels only), main CTC as before; (b) during inference, main CTC beam search, optionally with base-syllable rescoring.

### 4.4 Tone Classifiers for Rescoring

A standalone tone classifier can be trained on your data and used as an additional rescoring signal. The Bantu Cantonese evidence reports "gains of 4–25% CER in explicit tone symbol settings for Cantonese and Bribri" with pitch-informed methods [11]. CantoASR's tone-aware instruction tuning using F0 mean, slope, duration, and speaking rate linked to tone categories gives further gains on top of Whisper fine-tuning [35].

For Fongbe, a **lightweight tone classifier** (trained on your 138h with F0 features + short audio context) can rescore N-best hypotheses by: computing the probability of the hypothesized tone sequence given the pitch contour, and interpolating this with the CTC beam score. This is conceptually similar to the TABR tone auxiliary head but deployed as a separate module. The classifier can be very small (a 2–3 layer LSTM or small CNN on F0 sequences) and fast on CPU.

**Evidence from SSL probing** [7]: Linear probes on wav2vec2 hidden states, with syllable-level average pooling, outperform F0 and MFCC baselines for tone classification. This suggests that your existing w2v-BERT encoder already encodes significant tone information in its continuous representations — the problem may be in how the CTC output layer converts these to discrete symbols, not in the encoder per se. A probe-style tone classifier operating on encoder outputs (not raw F0) might be more powerful.

### 4.5 Fongbe-Specific Context

**Annotation noise**: The JML corpus (700h total, ~351h transcribed with tone marks) has significant tonal annotation noise — 25.6% of word forms had more than one tonal spelling before review, review changed more than a third of utterances, and tone-mark density varied from 0.377 to 0.495 per vowel across annotators [18]. Your 138h of training data almost certainly contains this noise. Training models that are robust to tonal annotation ambiguity is therefore important.

**Evaluation**: The Zindi competition metric is Weighted Word Error Rate applied to tone-marked syllables from syllabify() — a tone error costs one syllable [28]. This directly penalizes single-syllable tone confusions and rewards your efforts to reduce them specifically.

**Current SOTA on Fongbe**: Fine-tuned MMS-300M achieves 9.48% WER and 3.96% CER on the ALFFA test set (78% relative WER reduction from the 2016 Kaldi baseline) [36]. On in-the-wild audio, quality drops dramatically (mean 36.5/100, 20% acceptable) [36][10], with tone errors as the primary failure mode [10][36]. Your 138h training set at competition quality is likely much larger than the 12.3h used for the MMS-300M fine-tune [36].

**Mid and downstep tones are hardest**: For African tonal languages generally, mid tones and downstep tones have the highest error rates (Yoruba TER 0.372, mid tone FER ~0.34; Uneme TER 0.402 with downstep most error-prone) [19][24]. This pattern likely applies to Fongbe. If your competition test data can be analyzed for which tone categories drive errors, targeted training data augmentation or classifier-guided rescoring could help.

---

## 5. Frugal CPU Deployment Considerations

### 5.1 Quantization Options and Their Trade-offs

**INT8 quantization** is the primary practical lever. The WeNet paper shows that INT8 quantization (via TorchScript) keeps CER essentially unchanged (5.58 vs 5.59 on AISHELL-1) while approximately **halving RTF** on Android (0.164 → 0.082 at full context) [2]. Server-side INT8 RTF was 0.072 at full context, single thread on a Xeon E5-2620 v4 [2].

**Sub-byte formats (INT4) are risky** for your architecture: they require pack/unpack operations that partially offset IO savings, lack native SIMD support on most CPUs, and can cause rapid accuracy degradation in convolutional layers [22]. INT8 benefits from native AVX2/NEON support and is the safer choice [22].

**CTranslate2** INT8 quantization of a w2v-BERT 2.0 model (580M parameters, used for African language ASR) achieves RTF 0.412 on 4 threads with WER change of only -0.003 versus FP32, with peak RSS 2.7 GB [23]. ONNX Runtime INT8 gives similar WER (-0.003) but higher memory (4.7 GB) [23]. On a single thread, the RTF will be ~2x higher: estimate RTF ~0.8–1.0 for CTranslate2 INT8 on a modern x86-64 single thread for a 580M model — borderline for your RTF≤1 constraint.

**Weight budget**: Your w2v-BERT 2.0 encoder at FP32 is roughly 580M × 4 bytes = 2.3 GB, far over budget. At INT8 it is ~580 MB — fits within 1 GB. Add a 5-gram KenLM (~100–300 MB for vocabulary-pruned), leaving ~100–400 MB for a rescorer. A 5M-parameter mini-BERT rescorer is ~20 MB FP32, negligible. A 25M-parameter TRA rescorer is ~100 MB FP32 or ~25 MB INT8.

**VibeVoice/BitNet approach**: heterogeneous quantization (INT8 for feature extractor, ternary/INT2 for LM decoder) achieves RTF<1 with 3 CPU threads (but RTF ~2.0 at 1 thread) for a 1.58 GB model [22]. The embedding and LM head layers must remain at Q6_K (6-bit) due to accuracy degradation at ternary [22]. Progressive QAT with alpha-blending is required for convergence; direct QAT from the start fails [22]. This approach is likely too complex to implement during a competition but is worth noting as a direction.

### 5.2 RTF Budget Analysis

The competition requires RTF≤1, single thread, x86-64, no GPU [28]. Based on available benchmarks:

| Component | Estimated Weight | Estimated RTF (1 thread) |
|---|---|---|
| w2v-BERT 2.0 INT8 (CTranslate2) | ~580 MB | ~0.6–0.8 |
| 5-gram KenLM (pyctcdecode, beam=16) | ~100–300 MB | ~0.1–0.2 |
| Mini-BERT rescorer (5M, INT8) | ~5 MB | ~0.05 |
| **Total** | **~700–900 MB** | **~0.75–1.0** |

This is tight. If Whisper-medium stays in the pipeline, it blows the budget entirely (Whisper-medium is ~1.5 GB FP32, ~380 MB INT8, but its RTF on CPU is likely >1 alone). **Whisper-medium cannot be in the final submission**; your Whisper rescoring gain must be distilled into a compact model.

### 5.3 Practical Deployment Stack

**Recommended stack** consistent with the leophill/w2v-bert-2.0-afrivoices-ea-6l example [23]:
- **CTranslate2** for w2v-BERT 2.0 INT8 (demonstrated 0.412 RTF at 4 threads, ~0.8 at 1 thread estimated)
- **pyctcdecode + per-language 5-gram KenLM** (beam width 100, alpha tuned with Optuna on dev set) [23]
- **Mini-BERT rescorer** (5M parameters, INT8, operating on text N-best lists)
- **Windowing** long audio at ~28s with 4s overlap to avoid memory spikes [23]

For the KenLM: the competition's 5-gram KenLM is already in place. The Whisper-LM paper confirms n-gram integration gives up to 51% WER reduction for in-distribution data and 34% for out-of-distribution when weights are optimized with Bayesian search (Optuna, 100+ trials) [17]. This suggests your beam search + 5-gram setup has room to improve by systematic LM weight optimization if not already done.

**Quantization-aware training (QAT)** is preferred over post-training quantization (PTQ) for large accuracy-sensitive layers. The VibeVoice paper shows progressive QAT with alpha-blending from 0 to 1 converges, while direct QAT fails [22]. If you have time for a training cycle, QAT of the w2v-BERT encoder could recover accuracy losses from INT8 PTQ.

---

## 6. Comparative Summary: Rescoring Approaches

| Approach | Gain (reported) | Audio-conditioned? | Weight cost | CPU RTF cost | Low-resource evidence | Risk |
|---|---|---|---|---|---|---|
| CTC + 5-gram KenLM (current) | Baseline | No | ~200 MB | Low | Strong [17][23] | — |
| MBR-CER + RoBERTa-PLL | 9% rel. WER [25][29] | No | ~300 MB | Medium | Moderate | LM domain mismatch |
| Mini-BERT MWER rescorer (5M) | 5–7% rel. WER [27][4] | No | ~20 MB | Low | Moderate | Needs MWER fine-tuning on N-best |
| Distilled mini-BERT from Whisper teacher | 7% rel. WER over baseline [4] | No (inference) | ~20 MB | Low | Moderate | Distillation stability |
| Audio-attention DLM (intermediate layers) | 7–8% WERR [34] | Yes | ~50–100 MB | Medium | Weak (English only) | Needs jointly trained encoder |
| Whisper-medium rescorer (current) | Small significant gain | Yes | ~1.5 GB (too large) | >RTF=1 | Direct (your data) | Cannot deploy |
| Hybrid CTC/attention (U2++) | 5–10% rel. CER [2][3] | Yes (joint) | 0 extra | Low extra | Moderate (150h) | Requires retraining |
| Auxiliary tone CTC (intermediate layer) | 5–10% rel. [13][21][26] | Yes (joint) | 0 at inference | 0 | Moderate (tonal) | Requires retraining |
| TRA transformer rescorer (25M) | 5–9% rel. WER [6][20] | No | ~100 MB | Low | Weak (English VA) | Large training N-best needed |
| Audio-conditioned LLM (Qwen2-Audio 7B) | ~22% rel. CER [35] | Yes | >7B (too large) | >RTF=1 | Moderate (Cantonese) | Cannot deploy |

---

## 7. Ranked Next Steps and Expected Gains

### Rank 1: Auxiliary Tone CTC Head on Intermediate Encoder Layer (Joint Training)
**Expected gain**: 5–10% relative syllable error rate reduction on tone confusions  
**Mechanism**: Attaches a secondary CTC head predicting tone-stripped base syllables (or tone categories only) to an intermediate layer (try layers 8–14 of the 24-layer w2v-BERT 2.0 encoder) with interpolation weight 0.05–0.1. Joint training with unfrozen encoder. Zero inference overhead.  
**Evidence**: 7.9–10.4% relative error reduction on Tujia tonal ASR [26]; 5.4–8.0% relative CER reduction on Mandarin Pinyin auxiliary CTC [13][21]; regularization gains documented across WSJ, AISHELL-1, TED-LIUM2 [32]  
**Risk**: Requires a retraining run. Optimal intermediate layer must be found by sweep (try every 2 layers). Using the last encoder layer hurts performance [13][21] — this is a hard constraint.  
**Implementation**: Define a secondary character set without tone diacritics (map "ó"→"o", "ò"→"o", etc.); attach CTC linear head at the target intermediate layer; add weighted loss (0.1 × auxiliary CTC + 0.9 × main CTC + possible 0.1 × attention decoder if training jointly)

### Rank 2: Discriminative MWER-Trained Mini-BERT Rescorer (Distilled from Whisper Teacher)
**Expected gain**: 5–7% relative WER on top of KenLM beam search, capturing Whisper's audio-conditioned signal in a deployable form  
**Mechanism**: Use Whisper-medium teacher-forced N-best scores as soft labels; train a 5M-parameter BERT (4 layers, hidden 320) with cross-entropy over posterior distributions + MSE over scores (distillation), initialized from character-level BERT pre-trained on Fongbe transcripts with MLM. Optionally add MWER fine-tuning after distillation.  
**Evidence**: Distillation closes 62–100% of teacher-student gap [4]; 5M BERT outperforms 4M LSTM by 3.1–7.8% relative [27]; MWER alone without MLM pretraining collapses (-3.2% relative) [27]  
**Risk**: Requires sufficient Fongbe text for BERT MLM pretraining (~138h × ~150 wpm = ~1.2M words, marginal for pre-training but sufficient for fine-tuning). Must maintain MLM objective during MWER fine-tuning. Must validate that training oracle gap is positive before MWER training.  
**Weight cost**: ~20 MB INT8; fits easily within budget

### Rank 3: MBR-CER Decoding with Character-Level LM (Fongbe-Tuned)
**Expected gain**: ~9% relative WER reduction documented for English CTC [25][29]; likely lower for Fongbe due to smaller LM training data  
**Mechanism**: Train a character-level language model on Fongbe transcripts (can be as simple as a 4-gram character LM for MBR risk computation, or RoBERTa-style bidirectional model at ~90M parameters). Rescore N=16 or N=32 hypotheses using MBR-CER (expected edit distance under the LM posterior) with temperature τ≈10.  
**Evidence**: 9.0% relative WER reduction on CTC model, significant in 11/13 conditions [25][29]; BERT PLL outperforms n-gram by 16.9% relative [5]  
**Risk**: Requires a Fongbe bidirectional LM. A character-level small transformer (~90M) trained on 1.2M words may generalize poorly. A character n-gram (4-gram) for MBR risk is weaker but more robust. The RoBERTa-PLL result used a large English-pretrained model — a Fongbe-specific small model from competition data may underperform.  
**Alternative**: Use a multilingual bidirectional LM (mBERT or XLM-RoBERTa) fine-tuned on Fongbe transcripts. These encode Fongbe as subword sequences but may not handle tone diacritics well.

### Rank 4: Hybrid CTC/Attention Joint Training with Unfrozen Encoder (U2++ Style)
**Expected gain**: 5–11% relative CER reduction versus CTC-only [2][3]; additional gain from L2R + R2L score combination [3]  
**Mechanism**: Train a bidirectional attention decoder (L2R + R2L, ~3 transformer layers each) jointly with the existing CTC head, sharing the unfrozen w2v-BERT 2.0 encoder. Train with weighted loss (CTC 0.3, L2R AED 0.35, R2L AED 0.35). At inference, use CTC prefix beam search to generate N-best, then rescore with combined L2R + R2L attention scores.  
**Evidence**: U2++ achieves 5–10% relative CER reduction over U2 and 10.8% over CTC prefix beam search [3]; attention rescoring outperforms autoregressive beam search in all U2++ settings [3]  
**Risk**: Requires a full retraining run with the encoder unfrozen — longer training time and potential instability. At 138h (similar to AISHELL-1 150h where this was tested), convergence should be achievable. Rescoring latency adds ~100–200 ms per utterance [2]. Attention decoder adds ~12M parameters (3 × 4M layers) well within weight budget.  
**Synergy with Rank 1**: Can be combined — add auxiliary tone CTC head at an intermediate layer AND train the attention decoder jointly.

### Rank 5: Audio-Attention Rescorer Using Intermediate Encoder Layers (Unfrozen)
**Expected gain**: 7–8% WERR over 4-gram KN baseline in English [34]; uncertain for Fongbe  
**Mechanism**: Replace your current frozen-encoder attention decoder with one that attends to intermediate encoder layer activations (not final layer) and is trained jointly with the encoder unfrozen. The audio-attention DLM approach [34] uses a CNN context encoder over acoustic embeddings from the first affine/early LSTM layer of the first-pass model, trained with MWER.  
**Evidence**: CNN over intermediate acoustic embeddings: 7.3% WERR; PyLSTM: 7.9%; TDNN: 8.0% [34]; attaching to the final LSTM layer degraded performance to 6.1% [34]  
**Risk**: This is essentially Rank 4 (joint training) extended with audio conditioning at intermediate layers. Requires careful choice of which intermediate layer to attend to (sweep needed). May overlap with Rank 1 and 4 gains.

### Rank 6: F0 Feature Augmentation + Lightweight Tone Classifier Rescorer
**Expected gain**: 4–7% relative CER reduction; direct targeting of single-syllable tone confusions  
**Mechanism**: (a) Append 3-dimensional interpolated F0 (normalized per speaker using Parselmouth) to the 80-dim FBANK input [2][9][11]; (b) Train a small CNN/LSTM tone classifier (3 layers, ~1M parameters) on (audio snippet, hypothesized tone sequence) pairs to rescore N-best hypotheses by P(tone sequence | audio).  
**Evidence**: 4–25% CER gains in explicit tone symbol settings for Cantonese and Bribri [11]; CantoASR tone-aware instruction tuning using F0 descriptors gives further gains on top of Whisper [35]; F0 is the primary pitch cue for lexical tone [7]  
**Risk**: F0 extraction on CPU is fast but adds ~5–10ms per utterance. The tone classifier must be trained on data where tone labels are reliable — annotation noise in JML corpus (~25% of word forms with multiple tonal spellings) [18] is a confound. Speaker normalization of F0 is critical (different speakers have different pitch ranges).

### Rank 7: Bayesian Optimization of KenLM Interpolation Weights
**Expected gain**: Variable; up to 51% WER reduction reported in literature (but under much more favorable LM-data conditions) [17]; realistic expectation is 5–15% relative WER reduction from your current beam search setting  
**Mechanism**: Use Optuna TPESampler (100+ trials) to optimize beam width, KenLM alpha (LM weight), beta (word insertion penalty) on your development set. This requires no retraining.  
**Evidence**: Whisper-LM paper achieves up to 51% WER reduction via systematic LM weight optimization [17]; pyctcdecode + 5-gram KenLM with per-language alpha ∈ {0.25, 0.5}, beta=0.0 used in a comparable African-language competition system [23]  
**Risk**: Very low. This is a free optimization pass on existing components. If not already done, it should be the first step.

---

## Critical Warnings and Failure Modes

**Warning 1: MWER training requires a meaningful oracle gap.** If your CTC model is near-converged, the training oracle gap may be near zero (as documented in [25][29]), causing MWER fine-tuning to collapse. Always measure the training-set oracle WER before attempting MWER. Your oracle@16 is "far better than top-1" on the test set, which is encouraging, but verify on the training set.

**Warning 2: Whisper-medium cannot be in the final submission** given RTF≤1 on 1 CPU thread. Its role must be as a teacher during development, with its signal distilled into a deployable model. The 1 GB weight cap alone eliminates Whisper-medium at FP16 (~1.5 GB).

**Warning 3: Annotation noise is severe.** JML corpus has ~25% of word forms with multiple tonal spellings and annotation changes in >1/3 of utterances [18]. Any tone-aware objective trained on this data will learn noisy tonal targets. Consider using only the validated (double-checked) 159h subset for tone-sensitive training components.

**Warning 4: Discrete SSL representations lose tone information.** If you use k-means-discretized representations of w2v-BERT for any downstream purpose, expect substantial tone information loss [30]. Use continuous latents.

**Warning 5: Final encoder layer is suboptimal for auxiliary objectives.** Attaching any auxiliary CTC head or attention to the last encoder layer hurts performance [13][21]. Always use intermediate layers (empirically, ~50–60% depth) for auxiliary objectives.

---

## References to Key Evidence

All numerical claims are drawn from cited primary sources. The most critical citations for this decision:
- CTC oracle gap anatomy and MBR-CER rescue: [14][25][29]
- Hybrid CTC/attention gains: [1][2][3]
- Intermediate layer auxiliary CTC: [13][21][32][33]
- TABR tone-auxiliary rescoring: [26]
- RescoreBERT MWER: [27]
- Distillation from teacher to small rescorer: [4]
- Audio-attention discriminative LM: [34]
- Tone encoding in SSL models: [7][30]
- ToneUnit / tone-aware discretization: [8]
- Latent Softmax for tonal languages: [9]
- F0-based tone conditioning (Bantu): [11]
- CantoASR audio-conditioned tonal correction: [35]
- Fongbe ASR results and error patterns: [36][10][18][28]
- CPU deployment / INT8 / CTranslate2: [2][22][23]
- KenLM integration with Whisper: [17]
- Fongbe/African language evaluation metrics: [19][24]
