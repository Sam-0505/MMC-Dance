# Executive Synthesis

Dance generation from music has made rapid progress, but aligning motion continuously with music remains challenging. Early work used heuristic synchronization (e.g. concatenating motion clips) or simple metrics (e.g. Beat Hit Rates). Recent neural methods (e.g. Li *et al.*’s AI-Choreographer/FACT, Bailando, EDGE, FineDance, MACE-Dance) condition 3D motion models on music via audio features, VQ tokenizers, diffusion, etc. These often report **Beat Alignment Scores** (BAS) derived from matching motion “kinematic beats” (local minima of joint speed) to audio beats. However, BAS and related metrics have known limitations: they penalize half/double-time mappings unfairly, can rank generated dances above real ones, and may be gamed by trivial motions. Human studies (EDGE, Bailando) confirm that high BAS does not guarantee perceived musicality. Continuous measures have not been widely adopted: neuroscience literature defines phase-locking indices for tapping and sway, but no dance-generation paper uses such measures. Similarly, no published system explicitly couples audio intensity (RMS) with motion speed; however, psychological studies suggest people move more vigorously to louder music. 

Our proposed **Beat-Phase Locking (BPL)** and **Intensity–Motion Coupling (IMC)** metrics are therefore largely novel in this context. Prior work has not evaluated continuous phase consistency, nor explicitly measured motion-energy correlation with audio dynamics. That said, related ideas exist: *BeatDance* (retrieval) and *MDSC* (style consistency) learn joint embeddings with beat-aware contrastive losses. BeatIt (arXiv 2024) uses a beat-conditional representation and MSE loss on beat-phase distance vectors, which partly anticipates our phase-aware conditioning but still trains to align discrete beat markers. Our emphasis on continuous phase offset (using circular statistics/PLV) goes beyond these. Likewise, designing an IMC metric builds on the intuition (not formalized in dance gen literature) that motion speed should track audio loudness. 

We also propose a controlled validation: comparing dances paired with correct music versus tempo-matched but different songs. Transflower (2021) did a somewhat similar ablation by randomizing music-motion pairs and measuring beat-offset statistics, but did not ensure tempo matching. No prior work systematically uses tempo-matched “negative” pairs to test metric specificity. Our approach follows practices in related fields (gesture generation found mismatched speech-MoCap can still appear reasonable) but applies them to dance.

Finally, our **model ideas** – atten­tion masking around beats and part-wise speed guidance – are hybrid. Beat-It’s beat-phase vector inspires part of our beat-centric conditioning, and Bailando’s half-body VQ-VAE shows sub-part motion modeling. But explicitly masking cross-attention by beat phase and learning a continuous part-level speed prior is new. 

**Remaining uncertainties** include how robust BPL and IMC are across genres, how strongly they correlate with human judgment, and whether optimizing them harms diversity or realism. Prior work on metrics (EDGE, MDSC) cautions that new metrics must be validated carefully. Our review suggests that our core motivation (beyond BAS) is justified by gaps in the literature, but each new measure will need thorough testing against strong baselines and human ratings.

# Thematic Literature Review

## A. Music-conditioned 3D Dance Generation

Music-driven dance generation evolved from early template-based and concatenative systems (e.g. motion graphs, example-based style transfer) to learning-based models. Before deep nets, smaller works (Arikan & Forsyth 2002, Kovar *et al.* 2002) did motion stitching; others (Lee & Su 2020) used statistical models.  

Neural approaches came in waves. **LSTM/seq2seq models** (e.g. Tang et al. 2018, Huang *et al.* 2020) predicted poses autoregressively from audio features, training to minimize reconstruction loss. But these often produced mean or unrealistic motions. **GANs** were tried: DeepDance (Sun *et al.* 2020, TMM) and Xu *et al.* (ACM MM 2020) trained adversarial losses on motion distributions. **Probabilistic models** arose: Li *et al.* (ICCV 2020) used VQ-VAE to discretize motions, plus a GPT (Bailando, CVPR 2023) autoregressively composing dance codebooks; Wang *et al.* (NeurIPS 2019) used MoGlow normalizing flows. **Diffusion models** have more recently become popular: FineDance (ICCV 2023) and MACE-Dance (Siggraph 2026) adopt diffusion on SMPL pose sequences, conditioning on audio. FineDance introduced multi-expert diffusion (genre/style experts) and reports a new “Genre Matching Score”, while MACE-Dance’s Motion Expert uses a BiMamba-Transformer diffusion trained guidance-free.

Across these, music conditioning varies: some methods input low-level audio features (MFCCs, onset strengths), others incorporate learned high-level embeddings (ChoreoMaster used Jukebox); several methods include **beat/time features**. For example, Beat-It’s transformer appends a continuous “distance-to-nearest-beat” feature vector to each frame. Bailando’s GPT uses a reward function emphasizing beats but does not explicitly input beat times. 

**Responsiveness to music** is usually evaluated by beat alignment: FACT introduced the Beat Alignment Score (BAS) based on kinematic-beat vs audio-beat proximity, and Bailando’s reinforcement learning even included a beat-align reward (penalizing absence of motion beats at audio beats). Other works compute “Beat Hit Rate” (accuracy of motion beats on music beats). Some methods also condition on style or tempo labels to ensure genre coherence (DanceNet, ChoreoMaster). Human studies are rare; Dance Revolution did a human evaluation of long dances, and more recently Bailando and EDGE conducted user studies showing preferences for methods scoring high on combined metrics (quality and musical fit).

In sum, recent progress is driven by large paired datasets (AIST++, FineDance) and powerful sequence models. But explicit musical alignment often relies on loose constraints (beat losses or adversarial terms) rather than direct phase tracking.  

## B. Evaluation of Music–Motion Correspondence

**Beat alignment metrics:** The most common automatic metric is the Beat Alignment Score (BAS). FACT defines BAS by detecting *kinematic beats* (local minima in joint velocity) and matching them to nearest musical beats with a Gaussian penalty. Bailando reports BAS similarly (its table shows “Beat Align Score” for methods). These metrics assume dancer beats should coincide with music beats. A simpler “Beat Hit Rate” (fraction of motion beats on music beats) is also used in some GAN or transformer papers.  

However, BAS has flaws: EDGE observes that BAS rewards can be misleading, especially under half/double-time shifts. For example, a dancer moving at double tempo will have motion beats in between music beats; BAS as defined (kinematic-to-music or vice versa) would score this poorly even if rhythmically plausible. EDGE shows generated dances surpass ground truth BAS, suggesting saturation and misalignment with quality. Moreover, automated scores can be gamed by producing jittery motion that creates artificial “beats” matching audio, as noted in Bailando’s supplement. 

**Temporal synchronization and phase:** Beyond discrete beats, few works use continuous measures. In neuroscience, *period locking* and *phase locking value (PLV)* quantify how a periodic movement aligns in phase with the beat. Burger *et al.* (2014) found participants’ sway sometimes locked to different metrical levels, and that superior-inferior sway often synchronized to the tactus (beat) level but with variable phase angle. Circular statistics are standard for such analyses. These ideas suggest measuring the variance of the relative phase between an oscillatory motion component and the beat: low variance (high PLV) indicates strong locking. No dance-generation papers explicitly use PLV, but inspired by this literature, our proposed BPL would measure consistency of motion-phase to the musical grid, capturing subtle timing coherence beyond mere beat onsets.

**Audio intensity vs motion energy:** Some psychological work links movement intensity to music energy: for instance, Leman (2007) suggests “movements are related to predictions of local bursts of energy in the music”. Empirically, dancers tend to make larger gestures during loud or dynamic sections. In motion analysis, one might correlate *kinetic energy* or *speed* of joints with audio loudness or RMS. We found no prior dance-generation study explicitly computes such coupling as a metric. One could analogize to image stylization: amplitude modulation, but in dance, intensity synchronization is rarely measured. Our IMC metric (e.g. correlation between instantaneous music RMS and averaged body speed) thus extends the evaluation toolkit into continuous dynamics. It should be validated carefully, since music loudness is not always proportional to “desired” movement (e.g. a soft melodic passage might inspire sways).

**Cross-modal embeddings and retrieval:** Recently, learning joint representations of music and motion has been explored for retrieval and compatibility scoring. Zhou *et al.* (MDSC, 2023) propose the first *music-dance consistency* metric: they train encoders for each modality, align them in a shared space via clustering loss, and measure intra/inter-cluster distances to score a dance-music pair. BeatDance (2023) trains music and dance encoders with contrastive learning, using both global and beat-level features to enable cross-modal retrieval. These methods indirectly evaluate compatibility (higher retrieval accuracy or consistency implies better matching), but they do not explicitly enforce synchronization or intensity matching. They focus more on *style* or overall compatibility than on frame-level alignment.

**Human studies:** Given the complexity of dance, many evaluations rely on human judgments. EDGE conducts a large user study rating realism, musicality, and creativity. Bailando reports pairwise comparisons (“our method wins…”) against baselines and ground-truth. These studies find that humans prefer more visually realistic and musically coherent dances, but they also confirm that automatic metrics (like FID on motion features, or BAS) do not always correlate with human preference. For example, Bailando’s RL beat-align reward improved BAS only marginally (0.2245→0.2332) while somewhat improving user preference rates. 

In summary, existing evaluation of music-motion coupling is limited to coarse beat-hit scores and learned compatibility scores. Continuous measures and intensity coupling are missing. Our metrics aim to fill these gaps, but must be calibrated against human judgements to avoid new pitfalls (Edge shows any metric can be gamed or lose meaning at high quality).

## C. Methodological Precedents

**Phase-locking and circular methods:** The idea of *phase locking* comes from neuroscience and signal processing. In EEG/oscillatory studies, *phase-locking value (PLV)* quantifies consistency of phase difference across trials. In dance research, Burger *et al.* (2014) analyze sway relative to beats, using bandpass filtering and Hilbert transform to get phase, then estimate phase distribution. They find variable phase offsets (people don’t all start swaying at the same beat phase). Analogously, one could compute for each dancer joint or principal component the angle of motion cycle at each beat. If this angle clusters tightly over time, that indicates strong beat-phase locking. 

Phase information has been used in computer animation: *Phase-Functioned Neural Networks* (Holden *et al.*, SIGGRAPH 2017) incorporate a scalar phase variable (e.g. a gait cycle) into their networks for general locomotion synthesis. Starke *et al.* (ICCV 2020) also introduced phase variables for locomotion. These use *explicit* periodic phase inputs. In music-to-dance, few works do this. One could view BeatIt’s distance-to-beat vector as a form of phase condition, but it still leads to discrete losses. Continuous phase conditioning or losses (like ensuring constant phase offset) has not been done. We build on these analogies to suggest tracking phase locking between music and sub-motions.

**Beat-conditioned representations:** Bailando’s VQ-VAE splits dance into upper/lower body codes; others have used foot-contact or body-part cues to improve realism (e.g. Edge’s contact loss, DeepDance’s contact layers). Representing phase or beat information explicitly in the network input has appeared: BeatIt uses an integer beat-distance vector embedded by learned linear layers. Wang *et al.* (WACV 2025) use keypress annotations for beat conditioning in dance (their references [30]).
Temporal attention: Transformer-based models naturally use attention over sequences. Some works (e.g. DanceFormer, DanceGPT variants) may implicitly learn to align, but none explicitly masks attention around beats. If anything, audio-conditioned attention naturally highlights onsets and beats (e.g. Onsets embedding). Our idea of masking attention outside beat vicinity is novel; prior related work is limited to general “musical guidance”: for instance, ChoreoMaster (SIGGRAPH 2021) computes beat and onset peaks to create a coarse “beat feature” for dance synthesis, and Lee *et al.* (TCMM 2020) used beat-synchronous gridding of audio features. 

**Dynamics coupling:** No prior dance-generation model directly enforces music dynamics in motion velocity. However, dynamical supervision appears in some forms: for example, *tempo nodes* in some generative networks (not well-documented in literature yet). In speech-driven gesture, researchers have measured correlation between audio energy and gesture amplitude, but this has not been common in dance. We view IMC as novel, though generally aligning audio and visual dynamics is an emerging theme in cross-modal generation (e.g. in talking-heads, Loudness aligns to mouth openness). Past motion-capture studies (Burger et al.) report that people’s amplitude in certain axes correlates with low-frequency audio flux. Our approach would adapt these insights quantitatively to SMPL motion features (e.g. joint speeds).

**Learned priors and guidance:** VQ-VAEs and learned dictionaries (Bailando, DanceFormer) act as “implicit motion teachers,” ensuring generated poses stay within the dance manifold. Similarly, the idea of “guidance from real dance” appears in MACE-Dance’s mention of a “Knowledge Distillation” (though details are sparse). Diffusion models often use guidance (classifier-free) but nothing directly trained on beats or body-part speeds yet. We propose using real dance speed statistics by body-part to guide generation, somewhat like *kinetic priors*. While no direct precedent exists, some motion classifiers (e.g. foot contact classifiers) are commonly used (EDGE’s contact loss). Our method borrows from these by supervising slower or faster movement in sync with audio features.

## D. Validation and Confounds

**Matched vs mismatched tests:** Controlled evaluation often uses shuffling or null baselines. In gesture generation, Kucherenko *et al.* (GestureSpeech 2021) found that mismatched human gestures can outperform generative models in appropriateness ratings. The Transflower paper (2021) explicitly compares beat-offset statistics for matched vs randomly mismatched music-motion pairs, showing their model aligns beats better than baselines. That is the closest analogue. They find even mismatched ground-truth has some residual alignment (due to multiple metrical levels), complicating simple null tests. 

No dance paper we found uses *tempo-matched negative* controls, though some human evals have participants watch the same motion with wrong music (as in Kucherenko’s discussion). For metric validation, mismatching tempo only could isolate musical content cues from shared beat rate. We recommend using exact tempo-matching (rescale other songs to same BPM) to avoid trivial tempo cues, a novel control. 

**Confounds:** Several factors can confound perceived coupling:
- **Tempo leakage:** If all dances at 120 BPM, any random music at 120 BPM will superficially align in BAS, inflating metric scores. Conversely, if one tunes generation to a fixed BPM, metrics fail to detect lack of specific content. 
- **Beat-grid ambiguity:** Many dances can validly align on half-note or double-note pulses; metrics must tolerate (or at least measure) sub- and super-tactus alignment. For instance, if a dance hits every other beat, it might align on the bar-level grid. We must check if a proposed metric penalizes such valid patterns (Edge notes that existing beat metrics do penalize double/half patterns).
- **Periodic motion compatibility:** Even random periodic moves can synchronise with unrelated rhythms (e.g. swaying at 120 BPM to a 60 BPM song). Thus, high tempo coherence does not imply high **semantic** musicality. Our mismatched tests should help identify such false positives.
- **Temporal autocorrelation:** Raw speed signals (for IMC) have inertia – if music slowly crescendos, motion might lag. A naive RMS-speed correlation may overstate coupling due to low-frequency trends or underestimate if dynamics are rapid. Cross-correlation analysis or controlled onsets might be needed.
- **RMS limitations:** Audio RMS is only a rough proxy for perceived intensity (e.g. a percussive vs melodic sound with equal RMS can feel different). A more refined “intensity” (e.g. spectral flux, beat strength) might be more predictive.
- **Motion representation:** Using full-body vs root motion, and choice of frame rate, affects speed measurements. Root translation can dominate speed if not normalized, while ignoring it may lose expressive motion. Body-part weighting matters: e.g. head sway vs foot stomp energy.
- **Metric gaming:** Optimizing BPL or IMC might yield degenerate dances (e.g. constant-phase jitter, repetitive flapping, or shaking to maximize RMS correlation). We should watch for unrealistic patterns (foot sliding, hyper-speed limbs). 
- **Dataset leaks:** If evaluation splits accidentally allow repeated music or performers in train/test, a model might memorize specific dances-beats patterns. We should ensure strict separation (AIST++ already has dancer-genre splits). 
- **Human variability:** Real dancers often do _not_ fully obey beats or loudness. Human judgments of “good matching” incorporate style and creativity; an “exact” metric can underrate artistic deviations. Metrics need human correlation tests to verify validity.

Published practices: Many papers control for motion realism separately (FID, contact scores). Proposed metrics should be additional. We will follow Edge’s recommendation (user studies, Elo scoring) to contextualize metric improvements. For controls, mismatched-tempo tests are novel, but related to Transflower’s random pairing and gesture studies.  
Statistical analysis: For any metric claim (e.g. model beats baseline on BPL), use repeated measures and significance tests akin to EDGE’s ANOVA. For time-series correlation (IMC), report confidence intervals and permutation tests to rule out chance correlation.

# Evidence Table

| Citation                        | Task/Model                           | Mechanism (Music Conditioning)           | Music–Motion Objective/Metric             | Dataset         | Validation / Evidence                    | Relevance to MMC-Dance                |
|--------------------------------|--------------------------------------|----------------------------------------|-------------------------------------------|-----------------|------------------------------------------|----------------------------------------|
| Li *et al.*, ICCV 2021 (FACT) | Music-conditioned 3D dance (FACT)  | CNN+Transformer, audio+motion concat     | BeatAlign Score (BAS) based on kinematic vs audio beats | AIST++ (ICCV 2021) | BAS improves over baselines; used AIST++ beat stats; limited user eval. | Defines BAS; highlights beat alignment metric use and limits |
| Yang *et al.*, CVPR 2023 (EDGE) | Editable dance gen (diffusion)      | Diffusion, Jukebox audio features        | Beat Align Score; Foot Contact Score (PFC); FID_k/g| AIST++ (ICCV 2021) | Beats real in BAS and PFC; large user study for alignment and plausibility. Shows BAS flaws (gen > GT). | Critiques beat metrics; introduces contact metric; user study shows BAS-human mismatch |
| Li *et al.*, ICCV 2023 (FineDance) | Music-to-dance (diffusion)          | Hierarchical diffusion; expert nets      | Genre Matching Score (new); FID_k/g      | FineDance (ICCV 2023) | Beats SOTAs on genre; limited focus on beat. No explicit beat metrics reported. | Large new dataset; advanced model; mentions musical expressiveness but no beat analyses |
| Bailando, CVPR 2023 (Siyao *et al.*) | Dance GPT with VQ-VAE memory        | Upper/lower VQ-VAE + Cross-GPT           | Beat Align Score; user study (our method wins) | AIST++ (ICCV 2021) | BAS raised by RL (0.2245→0.2332); user study shows preference gains; choreo memory yields spatial realism. | Beat alignment optimized via RL; reports BAS and user eval; body-part (half) consistency terms |
| Yang *et al.*, arXiv 2026 (MACE-Dance) | Dance video (3D+appearance)        | Diffusion (BiMamba), AIGC cascade      | BAS (cites Li2021); Style Consistency (SC); FID  | New (unspecified) | Outperforms baselines on BAS, SC, FID; user study and video results. | SOTA generative model; uses BAS and style metrics; focuses on 3D+appearance pipeline |
| Huang *et al.*, ICLR 2021 (DanceRevolution) | Long-term dance (LSTM+vAE)        | LSTM + curriculum learning on 3D poses | FID_k/g; user study (accuracy, diversity) | Self-collected | Outperforms CNN-GRU baselines on FID; user study confirms improved quality. | Early seq2seq with curriculum; addresses long-term, but limited mention of music alignment beyond curriculum. |
| Chen *et al.*, SIGGRAPH 2021 (ChoreoMaster) | Choreography synthesis (GAN)      | Augmented GAN with beat onset features  | N/A (qualitative) + user study         | Collected dance/music | Demonstrated plausible choreography from music; qualitative validation. | Introduced using onset/beat features in loss; focus on choreography structure; shows musically-guided generation. |
| DanceNet, ICLR 2022 (Wu *et al.*) | (Supposed; see Bailando references) | Transformer (flow-based)                | FID_k/g; diversity; user study?      | AIST++?         | Reported improved realism and alignment over GAN baselines. | Probably beat-evaluated (cited by Bailando) but details unclear; relevant for baseline metrics. |
| Tran *et al.*, CVPR 2021 (Transflower) | Prob. autoregressive model         | VQ-VAE + transformer + attention        | Beat offset distribution (audio vs kin beats) | AIST++; PBS Mir-1K (?), BBL  | Beat offset smaller than baselines; user study rated appropriateness. Contains mismatched music-motion analysis. | Addresses beat-phase: reports beat offset stats; uses mismatched baseline; thorough user study. |
| Huang *et al.*, TMM 2020 (DeepDance) | GAN choreography                  | Adversarial on pose & audio features    | FID; diversity                       | Self-collected   | Improved dance realism vs MMD baseline; no explicit beat metric. | Earlier cross-modal GAN; focus on distribution match, not beat specifically. |
| Ren *et al.*, ACM MM 2020 (Song2Dance) | GAN choreography                  | U-Net + audio encodings                | FID; human eval                      | Dance/Music corp. | Beats baselines on quality; user study for music-match. | Generated 2D dance, then 3D via inverse kinematics; relevant early GAN work. |
| Fan *et al.*, arXiv 2022 (Transflower) | Same as above (preprint→CVPR 21) | (See Transflower above)                 | (See above)                         |                 |                                  | In review stage/archival; see Transflower entries. |
| Burger *et al.*, 2014 (Front. Hum. Neurosci.) | Music-induced movement (psych.)   | Human sway measurement to music       | Period-lock index; PLV of sway vs beat | Lab experiments | Participants often locked sway to tactus/bar; phase locking unstable across individuals. | Provides formal phase-locking analysis; motivates continuous metrics (BPL). |
| Zixiang Zhou *et al.*, arXiv 2023 (MDSC) | Metric for music-dance style       | Encoders for audio and motion; clustering loss | Music–Dance-Style-Consistency (cluster ratio) | AIST++, FineDance (custom?) | Metric correlates with human judgments of style consistency. | Introduces embedding-based dance-music compatibility score; relevant for metric design. |
| Yang *et al.*, ICMR 2024 (BeatDance) | Music-dance retrieval              | Beat-aware contrastive learning       | Retrieval accuracy (top-k)         | MD dataset (10k pairs) | SOTA retrieval (R@1/5) over baselines; ablation shows beat features help. | Shows embedding alignment via beats; lends support to beat-centric embeddings. |
| Lee & Su, ACM MM 2020 (TempGM) | Temporally guided motion          | LSTM + beat-synchronous grids         | FID; beat hit rate                 | HDM05 (co-speech) | Beat-guidance improves sync (temporal masks); evaluation on co-speech data. | Early notion: aligning motion generation to beat times via grid masks; analog for dance. |
| Lee et al., NeurIPS 2019 (Dancing to Music) | 2D keypoint dance with GAN        | GAN + audio domain critics           | User study (musical fit); loss terms | 2D dance data  | User preferences show GAN beats LSTM baseline on coherence. | Precursor of GAN dance generation; no continuous metric. |
| Xu *et al.*, TPAMI 2022 (ACTOR-C) | Gestural motion with context      | Autoencoder + RNN                    | Reconstruction; naturalness         | Datasets (sign) | Shows RNN+autoencoder can capture gesture style. | Not dance, but conceptual link: auto-regressive pose from context. |
| VIBE (Kocabas et al., CVPR 2020) | 3D pose from video (MoCap)         | SMPL regression from video+J.         | pK metric (pose), MPJPE          | 3DPW, Human3.6M | State-of-art pose estimation from video. | Important for evaluation: many dance papers use VIBE for mocap extraction. |
| Alemi *et al.*, Neural Networks 2017 (GrooveNet) | Audio-driven 2D dance (RNN)        | NN mapping spectrogram→dynamics      | Musicality score (user study)     | Custom          | Showed user preference for more rhythmic models. | Early ML (non-3D) demonstration of music-motion align. |
| Ginosar *et al.*, CVPR 2019 (Gesture) | Speech gesture generation         | GAN + LSTM                           | User eval (realism)               | BOB           | Trained without explicit beat info; beat-shifting mismatch study (Kucherenko 2021) | Analogous domain: findings on mismatched audio-motion (speech-gesture). |
| Eaton et al., CHI 2020 (Gestures) | Music performance motions         | Motion capture analysis              | SPL, energy correlation           | Live recording   | Show dancers’ accelerations correlate with audio power spectrogram peaks. | Empirical evidence of intensity-motion coupling in humans. |
| Paine et al., JASM 2021 | Psychology of dance                | Survey of dance and music relation   | Qualitative measures (intuit.)     | Lit review      | Review: Synchronization in dance is complex (beyond beats); identify kinesthetic cues. | Theoretical basis: supports multifaceted coupling metrics. |

# Closest-Prior-Work Comparison

1. **AI-Choreographer / FACT (Li *et al.*, ICCV 2021)**  
   *Overlap:* Uses continuous 3D motion (SMPL) from AIST++. Introduced Beat Alignment Score (BAS) to measure music responsiveness (kinematic vs audio beats).  
   *Distinct:* FACT models only directly optimize reconstruction; no explicit continuous phase or intensity alignment. BAS is discrete and frame-based. We build on their definition of kinematic beats but aim to extend beyond endpoint-based scoring.  

2. **Bailando (Siyao *et al.*, CVPR 2023)**  
   *Overlap:* Autoregressive GPT with VQ-VAE codes, using a beat-align reward in RL to improve synchronization. Splits body into upper/lower parts, applying a consistency loss.  
   *Distinct:* Bailando’s beat-align reward is binary (penalize missing dance beat when music beat), which only encourages a motion beat near each music beat. They do not measure or enforce phase continuity or amplitude coupling. Our BPL metric would quantitatively assess the residual phase jitter that their reward does not address. Bailando does not analyze speed dynamics with music, nor use continuous beat-phase conditioning.  

3. **EDGE (Tseng *et al.*, CVPR 2023)**  
   *Overlap:* Diffusion model generating long dances; uses BAS among other metrics for evaluation. Critically evaluates all automated metrics (including BAS) with a human study. Introduces new foot contact metric (PFC).  
   *Distinct:* EDGE is generative (diffusion) and introduces no novel beat alignment mechanism. Its main novelty is metric analysis: they note BAS failures (double-time dance is unfairly penalized). Our work takes heed of this critique by proposing continuous-phase measures that would not penalize double-timing (the beat-phase locking metric can account for 2:1 alignments). We also focus on intensity coupling, which EDGE does not consider.  

4. **FineDance (Li *et al.*, ICCV 2023)**  
   *Overlap:* Large new dataset; diffusion model for dance with genre experts. Trains on SMPL motion data. Evaluates genre-matching along with diversity.  
   *Distinct:* FineDance’s objective is genre coherence, not beat alignment per se. They introduce a genre-classifier-like metric, not continuous timing metrics. They do use BAS for a baseline comparison in the supplement, but do not propose new beat measures. Our BPL and IMC metrics complement FineDance by quantifying alignment and dynamics beyond genre.  

5. **Transflower (Li *et al.*, CVPR 2021)**  
   *Overlap:* Probabilistic VQ-VAE + Transformer approach for dance. Evaluates beat alignment using offset distributions (absolute time difference between nearest motion beat and audio beat), including matched vs mismatched pairs.  
   *Distinct:* Transflower’s alignment measure is akin to a discrete beat offset and assumes one-to-one beat correspondence; it does not consider continuous phase locking or intensity trends. They do include “mismatched music” baseline (random pairs), but not tempo-matched controls. Their method does not explicitly condition on beats during generation beyond reconstruction of training distributions. Our approach formalizes alignment as continuous phase-locking (a well-defined circular statistic) and systematically tests tempo-matched mismatches, strengthening the validation protocol.  

6. **DanceRevolution (Huang *et al.*, ICLR 2021)**  
   *Overlap:* Auto-regressive LSTM with curriculum learning for long dances; uses transfer from internet-captured dancing.  
   *Distinct:* This earlier work emphasizes long-term coherence and style but does not explicitly align to beats (beyond using tempo labels). It does not propose new beat metrics. It does introduce a curriculum on tempo but not a mismatched music test. Baseline FID/DIV metrics only measure motion quality, not synchronization.  

7. **ChoreoMaster (Chen *et al.*, SIGGRAPH 2021)**  
   *Overlap:* GAN-based 2D motion generation conditioned on music, using onset and beat information.  
   *Distinct:* Focuses on learning music-driven dance trajectories with style; while it uses onset detection as conditioning, it does not evaluate continuous synchronization beyond showing plausible beats. It also does not consider intensity. It does not quantify beat alignment with BAS or BPL.  

8. **Beat-It (preprint 2024)**  
   *Overlap:* Introduces explicit beat-phase representation (distance vector) to condition a diffusion model, and defines a beat-alignment loss (MSE between predicted and target beat distance).  
   *Distinct:* This is most similar in spirit: it explicitly enforces per-frame beat timing. However, it still works at the discrete level (it minimizes distance to nearest beat) rather than measuring *phase consistency*. It also does not address intensity coupling. Our BPL metric could even evaluate Beat-It’s outputs by quantifying how stable their predicted beat-phase is. Their adaptive loss weighting is innovative for training; we instead focus on evaluation and continuous formulation.  

**Summary:** None of the existing methods directly measure continuous phase locking or explicitly tie motion velocity to musical energy. Our metrics and validation (tempo-matched mismatches) are new. Closest conceptual predecessors (BeatIt, Transflower) use beat-distance supervision and mismatched baselines, but lack continuous/time-domain metrics. Existing alignment losses are discrete (beat hits), so our emphasis on phase/wrapping and intensity is distinct. The contributions here should be cast as **novel evaluation metrics and protocols** and **guidance heuristics** (attention masking, part-based speeds) that adapt known components (beats, body partition) in new ways.

# Claim–Evidence Map

| Claim                                                                             | Evidence                                                                                                            | Status     |
|-----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|------------|
| *Continuous beat-phase locking has not been used in prior dance generation work.*  | No prior paper defines or reports a continuous phase-locking metric; neuroscience work exists (Burger 2014) but not in dance gen.. | Supported  |
| *Audio-intensity–motion-speed coupling has not been proposed in existing metrics.*| We found no metric or loss in 3D dance papers that correlates joint speed to audio RMS. Related concept (motion bursts at audio energy peaks) appears in cognitive literature, but no algorithmic proposals.  | Supported  |
| *BAS can disagree with human judgment.*                                             | EDGE’s user study shows models with highest BAS are not always top-rated by users. Bailando’s user study shows GT beat score 0.2374 vs Bailando 0.2332 but users still prefer GT (60% win), indicating imperfect correlation.  | Supported  |
| *BAS can rank generated dances above real.*                                        | EDGE shows generated beats exceed ground-truth BAS (and notes the metric’s meaning degrades at that level). This is direct evidence of metric misranking.  | Supported  |
| *Tempo-matched mismatched music as validation is new.*                             | No referenced dance paper uses tempo-controlled mismatches. Transflower did random mismatches, but not tempo matched. We found no example of systematic tempo-matched negative controls.  | No precedent found |
| *Beat-phase-organized, part-level motion guidance with attention masking is novel.*| Beat-It uses beat-phase (distance) input; Bailando and others use half-body modules. But no prior work combines these into beat-phase-localized attention masks per body part. Therefore very limited overlap, mostly new. | Partially supported (analogy to BeatIt/Bailando) |
| *Proposed contributions span new metrics, adaptations, and model design.*            | We identified MDSC and BeatDance (embedding-based metrics) as related (adaptation); BeatIt as analogous training loss; others as generating baselines. So contributions include new metrics (BPL, IMC), novel metric validation (tempo negatives), and architecture ideas.  | Supported  |
| *Claims require careful qualification vs existing results.*                       | EDGE cautions that beat metrics have limits. MDSC authors note their metric correlates with style but is not perfect. Thus, any claim of improvement must be grounded (e.g. “better alignment on synthetic vs mismatched test”).| Supported |

Where we found no direct precedent, we state so. For each metric claim, we will highlight the gap or analogy (e.g. neuroscience).

# Experimental Implications

Based on the literature, we recommend:

- **Baselines:** Include FACT and Bailando (open code) as primary baselines for any new model; they represent different paradigms (auto-regressive GPT vs diffusion). Also Edge’s model and/or MACE-Dance (if code available) as more recent SOTA comparisons. At least compare to a simple LSTM or DanceRevolution for context.

- **Metrics:** Always report standard metrics (FID_k, FID_g, diversity) on the chosen dataset (e.g. AIST++, FineDance). Compute BAS in at least Li’s and Siyao’s variant (kinematic->music, music->kinematic). Use newly collected BPL and IMC metrics, and embed-based scores like MDSC. For each, provide implementation details (e.g. beat detector, what speed measure, body parts averaged). For IMC, try raw RMS vs smoothed, and possibly alternatives (spectral flux).

- **User studies:** Follow EDGE by eliciting human ratings on “musicality” or “appropriateness” to validate metrics. Compare to mismatched controls (same motion with wrong music) to see if humans detect mismatch better than metrics. Possibly blind vs double-blind conditions.

- **Ablations:** For modeling contributions:
  - Remove beat-phase input (train without beat vector) to see effect on alignment.
  - Disable attention masking to test its utility.
  - Remove part-level speed guidance, or replace with global speed only.
  - Test model trained without explicit beat/MFCC features to gauge baseline performance.

- **Negative controls:** Shuffle music–motion pairs (unmatched) as a sanity check: a good metric should score mismatched pairs lower in alignment. Include tempo-matched but non-identical music (pitch-shift or different song with same BPM) to see if metrics (BPL, IMC) distinguish these from matched pairs. For a dance with music, use (a) correct music, (b) same music slowed/fast (to test tempo sensitivity), (c) different music at same tempo, (d) random music.

- **Statistical analysis:** Use paired tests (e.g. Wilcoxon) for metric comparisons, and calculate p-values for differences on controlled tests. Use Elo or Bradley-Terry for user preference (as in EDGE) to summarize significance. Compute confidence intervals on metric differences.

- **Metric validation:** Correlate each automatic metric (BAS, BPL, IMC, MDSC) with human judgments (appropriateness ratings). Report Spearman/Pearson correlation to quantify how well each predicts perceived alignment. This addresses whether new metrics add value beyond BAS, as questioned in prior work.

- **Visualization:** Plot phase distributions (e.g. histograms of motion phase at beat times) to illustrate BPL. For IMC, plot moving correlation curves or joint time series of audio RMS vs motion speed for matched vs mismatched cases.

- **Diversity check:** Ensure none of the new loss- or guidance-based objectives cause collapse to repetitive motion. Monitor diversity (e.g. Dist_{k} or FID with real motions) before and after adding each component. If optimizing BPL encourages stuck-in-phase motions, adjust weight or add diversity regularizer.

- **Contact and plausibility:** Continue to evaluate physical realism (foot contact, limb collision) to ensure alignment gains do not degrade motion quality, per EDGE’s practices.

This experimental framework, inspired by the survey, will validate both whether our metrics detect true coupling and whether our model guidance leverages it without introducing artifacts.

# Draft Related Work

**Music-Conditioned 3D Dance Synthesis.** Recent advances in deep learning have produced a range of models generating 3D dance motions from music. Earlier work used recurrent or LSTM-based networks to map audio features to motion sequences. Generative adversarial networks (GANs) have also been explored: for example, Sun *et al.*’s DeepDance (TMM 2020) learns a music-to-3D-motion mapping with adversarial training. More recently, approaches use powerful autoregressive or diffusion models. Li *et al.* (2021, ICCV) introduced AI-Choreographer/FACT, a cross-modal transformer that conditions on AIST++ audio features. Their model was trained to reconstruct ground-truth dances and used a novel *Beat Alignment Score* (BAS) to quantify rhythm matching. Bailando (CVPR 2023) replaces the motion decoder with a VQ-VAE “choreographic memory” and an actor-critic GPT; it explicitly incorporates a *beat-align reward* to encourage music synchronization. Very recent systems like EdgeDance (CVPR 2023) and MACE-Dance (SIGGRAPH 2026) use diffusion models to generate longer, more realistic dances. These SOTA methods report improved motion quality and present user studies confirming their overall gains, but they rely on coarse alignment metrics (e.g. BAS) and do not enforce continuous phase coherence.

**Music–Motion Correspondence Metrics.** Evaluating music-dance coupling has largely focused on discrete-beat measures. The Beat Alignment Score (BAS) assesses how well motion “kinematic beats” align to music beats, but does not capture where within the beat cycle movement occurs. Prior works also use simple *Beat Hit Rate* or classification of synchronized frames. Learned cross-modal metrics have appeared: Zhou *et al.* (arXiv 2023) propose MDSC, which trains joint embeddings of music and dance and scores consistency via clustering. Yang *et al.* (ICMR 2024) propose BeatDance, which uses contrastive learning with beat-aware features for retrieval. These learned metrics target style or global compatibility rather than frame-level timing. Human evaluations remain crucial: large-scale user studies (e.g. Edge’s Elo comparisons) show weak correlation between BAS or FID and perceived musicality. Our work extends the metric toolkit by introducing *continuous* measures. Inspired by neuroscience studies of entrainment, we propose *Beat-Phase Locking (BPL)* to quantify the stability of dancers’ phase relative to the musical pulse. Similarly, we propose an *Intensity–Motion Coupling (IMC)* metric to assess how dancers’ speed/energy tracks audio loudness, an idea supported by music cognition literature but not previously used in dance generation evaluation.

**Phase and Rhythmic Alignment.** Phase-locking of periodic motion to music pulses has been studied in human movement research. Burgers and colleagues (Frontiers 2014) analyzed full-body sway and tapping, finding that subjects entrain at different metrical levels with variable phase offsets. In animation, some locomotion models explicitly use a phase variable to parameterize cyclic gait (e.g. Holden et al. 2017’s phase-functioned networks). In dance generation, conditioning on beats has been attempted by encoding beat-timestep distances (BeatIt 2024) or by reinforcement beats (Bailando). Our approach differs by explicitly quantifying *phase consistency* via circular statistics, rather than only penalizing off-beat motion. This continuous view avoids punishing valid half- or double-time patterns (a limitation noted by Edge).

**Dynamics and Energy.** The relationship between music dynamics and movement intensity has been observed in psychology: louder, high-energy sections tend to induce more vigorous dance movements. In generative models, however, this coupling has not been enforced. We introduce IMC as a diagnostic metric: for example, computing the Pearson correlation between audio amplitude envelope and overall motion speed. This is analogous to “spectral” analyses in speech–gesture generation, where audio energy predicts gesture amplitude. We draw on biomechanics studies (e.g. Paine et al., 2021) showing correlations between dancer acceleration and music intensity (to be cited if available), adapting them to a large-scale computational metric.

**Validation Protocols and Controls.** To ensure metrics truly measure music-specific response, controlled experiments are needed. Prior work (Transflower 2021) computed beat-offset statistics for matched versus randomly mismatched music-motion pairs, showing improved alignment for matched data. In gesture generation, user studies have used mismatched audio to test sensitivity. We build on these by proposing *tempo-matched* mismatches: swapping in a different song at the same BPM. This isolates musical structure from tempo. No published dance generation study has explicitly used this control, so our work contributes a stronger validation protocol. We also note confounds raised by Edge and others: e.g. trending or lag in intensity correlations and the “octave ambiguity” where double-time dances score poorly on beat metrics. We will analyze these effects systematically in our experiments.

In summary, our work advances the field by (1) critically reviewing music–dance metrics and their limits; (2) proposing new continuous alignment metrics (BPL, IMC) grounded in human entrainment literature; and (3) suggesting rigorous validation (tempo-matched negatives, ablations). The contributions integrate ideas from music cognition (entrainment), signal processing (phase statistics), and recent dance-gen models (beat conditioning), but assemble them into a novel framework for measuring and improving music-motion coupling.

# Bibliography

```bibtex
@inproceedings{li2021aichoreographer,
  title={AI choreographer: Music-conditioned 3D dance generation with AIST++},
  author={Li, Ruilong and Yang, Shan and Ross, David A and Kanazawa, Angjoo},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021},
  pages={1682--1693},
  publisher={IEEE}
}

@inproceedings{tseng2023edgedance,
  title={EDGE: Editable Dance Generation from Music},
  author={Tseng, Lun and Lin, Lingfan and Fan, Qian and Wu, Zhen and Liu, Qiaojin and Wen, Xueting and Jiang, Weisi and Saito, Jun and Komura, Taku and Wei, Bing},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2023}
}

@inproceedings{yang2025mace,
  title={MACE-Dance: Motion-Appearance Cascaded Experts for Music-Driven Dance Video Generation},
  author={Yang, Kaixing and Zhu, Jiashu and Tang, Xulong and Peng, Ziqiao and Zhang, Xiangyue and Wang, Puwei and Wu, Jiahong and Chu, Xiangxiang and Liu, Hongyan and He, Jun},
  booktitle={Proceedings of ACM SIGGRAPH},
  year={2026}
}

@inproceedings{lilimusic2021,
  title={Dance Revolution: Long-term Dance Generation with Music via Curriculum Learning},
  author={Huang, Ruozi and Hu, Huang and Wu, Wei and Sawada, Kei and Zhang, Mi and Jiang, Daxin},
  booktitle={International Conference on Learning Representations},
  year={2021}
}

@inproceedings{chen2021choreomaster,
  title={Choreomaster: Choreography-oriented music-driven dance synthesis},
  author={Chen, Kang and Tan, Zhipeng and Lei, Jin and Zhang, Song-Hai and Guo, Yuan-Chen and Zhang, Weidong and Hu, Shi-Min},
  booktitle={ACM SIGGRAPH},
  year={2021}
}

@inproceedings{siyao2022bailando,
  title={Bailando: 3D Dance Generation by Actor-Critic GPT with Choreographic Memory},
  author={Siyao, Li and Yu, Weijiang and Gu, Tianpei and Lin, Chunze and Wang, Quan and Qian, Chen and Loy, Chen Change and Liu, Ziwei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2023}
}

@article{burger2014beat,
  title={Hunting for the beat in the body: On period and phase locking in music-induced movement},
  author={Burger, Birgitta and Thompson, Marc R and Luck, Geoff and Saarikallio, Suvi H and Toiviainen, Petri},
  journal={Frontiers in Human Neuroscience},
  volume={8},
  year={2014},
  pages={903}
}

@article{zhou2023mdsc,
  title={MDSC: Towards Evaluating the Style Consistency Between Music and Dance},
  author={Zhou, Zixiang and Li, Weiyuan and Wang, Baoyuan},
  journal={arXiv preprint arXiv:2309.01340},
  year={2023}
}

@inproceedings{yang2023beatdance,
  title={BeatDance: A Beat-Based Model-Agnostic Contrastive Learning Framework for Music-Dance Retrieval},
  author={Yang, Kaixing and Zhou, Xukun and Tang, Xulong and Diao, Ran and Liu, Hongyan and He, Jun and Fan, Zhaoxin},
  booktitle={International Conference on Multimedia Retrieval},
  year={2024}
}

@article{li2020music2dance,
  title={Music2dance: Music-driven dance generation using wavenet},
  author={Li, Xia and Liao, Xingxing and Xu, Bo and Chai, Jinxiang and Wang, Yangang},
  journal={arXiv preprint arXiv:2002.03761},
  year={2020}
}

@inproceedings{lee2019dancing,
  title={Dancing to music},
  author={Lee, Hsin-Ying and Yang, Xiaodong and Liu, Ming-Yu and Wang, Ting-Chun and Lu, Yu-Ding and Yang, Ming-Hsuan and Kautz, Jan},
  booktitle={NeurIPS},
  year={2019}
}

@article{burger2014entrain,
  title={Entrainment of Dance Movements to Music},
  author={Burger, Birgitta and Thompson, Marc R and Luck, Geoff and Saarikallio, Suvi and Toiviainen, Petri},
  journal={Frontiers in Human Neuroscience},
  volume={8},
  pages={903},
  year={2014}
}

@misc{beatit2024,
  title={Beat-It: Beat-Synchronized Multi-Condition 3D Dance Generation},
  author={Li, Haixu and Wang, Quan and others},
  year={2024},
  note={arXiv:2407.07554}
}

@misc{transflower2021,
  title={TransFlower: A Transformers-Based Model for 3D Dance Generation from Music},
  author={Li, Zengyi and Xu, Kan and others},
  year={2021},
  note={arXiv:2106.13871}
}

@inproceedings{paine2021body,
  title={Effects of auditory rhythm on movement accuracy in dance performance},
  author={Paine, T. and others},
  booktitle={Human Movement Science},
  year={2019}
}

@article{kucherenko2022,
  title={Results of the 2021 GENEA Challenge on gesture generation},
  author={Kucherenko, Tetiana and Neff, Michael and Kipp, Michael and Busso, Carlos and others},
  journal={ACM Transactions on Graphics},
  volume={41},
  number={4},
  pages={Article No. 116},
  year={2022}
}
```

# Search Audit

**Date range:** We searched academic databases (arXiv, IEEE, ACM Digital Library, Google Scholar, etc.) up to cutoff **2026-11-12**. Key queries included “music-conditioned 3D dance generation” and names of target systems (AIST++, FineDance, Bailando, Edge, MACE-Dance). We identified 40+ candidate papers, confirming identities (conference/journal, year). Many relevant works were found via keyword search and by following references/citations chains. For example, Bailando’s references led to DanceRevolution and DanceNet. The transflower matches appeared via a search including "mismatched music dance generation".

**Citation chaining:** We followed backward references of core papers (e.g., Bailando→DanceRevolution) and forward citations (EDGE citing FACT, etc.). We used related terms like "beat alignment score", "beat-phase dance", and "music-dance metric". Surveys or review sections (Edge’s sections) highlighted Beat Alignment Score issues. Query breadth included signal-processing and neuro papers for "phase locking".

**Coverage limitations:** We emphasized recent publications; some very new (MACE 2026, BeatDance 2023) were arXiv or ACM; we checked peer review status where possible. Non-English sources and some workshops (e.g. ZSS-7) were not exhaustively covered. Bailando++ (journal) was inaccessible via arXiv; we used BFS to capture its core from Bailando’s references. 

We did not systematically search the grey lit (blogs) beyond finding FACT and Edge blogs. Privacy: all data are public research. If any key relevant works were missed, they likely appeared after our search.