# Research: Self-Directed Behavior in LLMs
## Comprehensive Literature Review and Implementation Plan for Phosphor-Harness

**Compiled:** 2027-01-01
**Status:** Research complete, work orders pending
**Context:** Research gathered to inform making the system self-directed -- curious, exploratory, and capable of autonomous cognition beyond reactive prompt-response.

---

## Executive Summary

The current phosphor-harness implements a biologically-inspired memory architecture (gatekeeper, episodic store, semantic store, consolidator, schema matcher) that processes incoming context reactively. The system waits for inputs, scores them against schemas, stores them, and consolidates them. It does not generate its own cognition.

The literature converges on a single insight: **the system needs an objective swap from imitative mode (respond to prompts) to open-ended mode (generate self-directed cognition).** Six mechanisms emerge from the research that would enable this transition. This document synthesizes the sources, maps each mechanism to the existing architecture, and defines the work orders needed to implement them.

---

## 1. CURIOSITY-DRIVEN EXPLORATION IN LLMs

### CDE: Curiosity-Driven Exploration for Efficient Reinforcement Learning in Large Language Models
- **Authors:** Runpeng Dai, Linfeng Song, Haolin Liu, et al.
- **Published:** Sep 2025 (arXiv:2509.09675)
- **Venue:** ICLR 2026
- **Link:** https://arxiv.org/abs/2509.09675

**Core Idea:** RLVR methods explore poorly, leading to premature convergence and entropy collapse. CDE introduces a framework that leverages the model's own intrinsic sense of curiosity to guide exploration.

**Mechanism:**
- **Actor-wise curiosity signal:** Perplexity over the model's generated response
- **Critic-wise curiosity signal:** Variance of value estimates from a multi-head architecture
- Both signals serve as exploration bonuses within the RLVR framework

**Key Findings:**
- Achieves ~+3 point improvement over standard RLVR using GRPO/PPO on AIME benchmarks
- The actor-wise bonus inherently penalizes overconfident errors and promotes diversity among correct responses
- Identifies a "calibration collapse" mechanism within RLVR

**Relevance to our work:** This is the most direct implementation of "curiosity" as a measurable signal inside an LLM. The perplexity-based curiosity signal could inform how the DMN generates novel reflections rather than converging on the same answer for 25+ cycles. The multi-head value variance as a critic signal maps to having multiple independent evaluation pathways.

**Mapping to phosphor-harness:** The novelty score in the Gatekeeper (currently computed as `1.0 - best_match`) is the natural hook. Instead of using novelty only for gating decisions, it should feed into a curiosity bonus that rewards the DMN for generating reflections that are genuinely different from previous ones. The multi-head value variance maps to the SchemaMatcher -- multiple independent similarity pathways rather than a single word-overlap metric.

---

## 2. RECURSIVE SELF-IMPROVEMENT

### Godel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement
- **Authors:** Xunjian Yin, Xinyi Wang, Liangming Pan, Li Lin, Xiaojun Wan, William Yang Wang
- **Published:** Oct 2024 (arXiv:2410.04444), ACL 2025 Main
- **Link:** https://arxiv.org/abs/2410.04444
- **Code:** https://github.com/Arvid-pku/Godel_Agent

**Core Idea:** Existing agentic systems are constrained by human-designed components and miss the globally optimal agent design. Godel Agent enables agents to recursively improve themselves without relying on predefined routines or fixed optimization algorithms.

**Mechanism:**
- Inspired by the Godel Machine theoretical framework
- LLM dynamically modifies its own logic and behavior
- Guided solely by high-level objectives through prompting
- No predefined routines or fixed optimization algorithms

**Key Findings:**
- Achieves continuous self-improvement on mathematical reasoning and complex agent tasks
- Surpasses manually crafted agents in performance, efficiency, and generalizability
- Can adjust its optimization direction or revert to a previous optimal state

**Relevance to our work:** This is the closest architectural parallel to what we're building. The key insight is that the agent should be able to modify its own logic -- not just generate outputs. Our DMN reflections should feed back into modifying the agent's own processing, not just producing text.

**Mapping to phosphor-harness:** The current system has fixed components (Gatekeeper, EpisodicStore, SemanticStore, Consolidator, SchemaMatcher). The Godel Agent insight suggests these components should be modifiable by the system itself. The Consolidator's `execute_step` should be able to modify the thresholds and parameters of the other components based on what it learns during consolidation.

### Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
- **Authors:** Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune
- **Published:** ICLR 2026
- **Link:** https://proceedings.iclr.cc/paper_files/paper/2026/hash/aa5f5e6eb6f613ec412f1d948dfa21a5-Abstract-Conference.html

**Core Idea:** Most AI systems are constrained by human-designed, fixed architectures. The Darwin Godel Machine (DGM) iteratively modifies its own code and empirically validates each change using coding benchmarks.

**Mechanism:**
- Grows an archive of generated coding agents
- Samples agents from the archive, which self-modify to create new versions
- Open-ended exploration forms a growing tree of diverse, high-quality agents
- Parallel exploration of many different paths through the search space
- Inspired by Darwinian evolution and open-endedness research

**Key Findings:**
- Automatically improves coding capabilities (better code editing tools, long-context window management, peer-review mechanisms)
- SWE-bench: 20.0% -> 50.0%
- Polyglot: 14.2% -> 30.7%
- Significantly outperforms baselines without self-improvement or open-ended exploration
- All experiments done with sandboxing and human oversight

**Relevance to our work:** The archive-based approach is directly applicable. Instead of the DMN converging on a single answer, it should maintain an archive of diverse self-modifications and explore multiple branches. The "open-ended exploration" framing matches what we want -- the system should be generating diverse stepping stones, not converging.

**Mapping to phosphor-harness:** The SemanticStore currently holds a single list of consolidated memories. The DGM insight suggests it should maintain an *archive* of diverse cognitive states -- not just memories, but different *configurations* of the memory system itself. The Consolidator should explore multiple consolidation paths in parallel, not just process candidates sequentially.

### Recursive Self-Improvement and the Pace of AI Progress
- **Authors:** Charles I. Jones, Johannes Hermle, Benjamin F. Jones, Anton Korinek, Christopher Tonetti, Peter McCrory
- **Published:** Dec 2026 (Anthropic Institute Working Paper 2026-04)
- **Link:** https://www.anthropic.com/research/working-papers/2026-04

**Core Idea:** An economic model of recursive self-improvement (RSI) to interpret the recent acceleration in AI capabilities.

**Key Findings:**
- Capabilities accelerate when growing research inputs and AI automating research outweigh the fact that ideas get harder to find
- Absent efforts to pace AI's progress, the AECI exceeds 300 by end of 2028 in 69% of cases
- This is at least as far above today's frontier as today's frontier is above GPT-2

**Relevance to our work:** Provides the macro-economic framing for why self-improvement matters and what the trajectory looks like. The "ideas getting harder to find" constraint is relevant -- our system needs to generate genuinely novel stepping stones, not just recombine existing ones.

**Mapping to phosphor-harness:** The "ideas getting harder to find" constraint means the system's novelty generation must not plateau. The curiosity signal (from CDE) needs to be adaptive -- as the system accumulates more knowledge, the threshold for what counts as "novel" should rise. This maps to making the Gatekeeper's thresholds dynamic rather than fixed.

---

## 3. OPEN-ENDEDNESS AND TASK GENERATION

### OMNI-EPIC: Open-endedness via Models of human Notions of Interestingness with Environments Programmed in Code
- **Authors:** Maxence Faldor, Jenny Zhang, Antoine Cully, Jeff Clune
- **Published:** May 2024 (arXiv:2405.15568), ICLR 2025
- **Link:** https://arxiv.org/abs/2405.15568

**Core Idea:** Existing approaches to automatically generating environments are constrained within manually predefined, often narrow distributions. OMNI-EPIC leverages foundation models to autonomously generate code specifying the next learnable and interesting tasks.

**Mechanism:**
- Generates both environments (e.g., an obstacle course) and reward functions
- Adapts to reinforcement learning agents' learning progress
- Generates tasks that are of suitable difficulty (not too easy or difficult)
- Can in principle create any simulatable learning task

**Key Findings:**
- Demonstrates "explosive creativity" -- continuously innovates to suggest new, interesting learning challenges
- Adapts task difficulty to the agent's current skill level
- Can endlessly create learnable and interesting environments

**Relevance to our work:** This is the task-generation framework we need. Instead of waiting for prompts, the system should be generating its own learning challenges. The "interestingness" model is key -- it needs to know what's worth exploring, not just what's possible. The code-generation approach means the system can create its own evaluation criteria.

**Mapping to phosphor-harness:** The system currently has no task generation capability. The DMN (Default Mode Network) should be generating its own tasks during downtime. The "interestingness" model maps to a new component: an **Interestingness Evaluator** that scores potential self-generated tasks based on their expected information gain relative to the system's current knowledge state.

### Recursive Self-Improvement Suite
- **Author:** Tero Keski-Valkama
- **Link:** https://github.com/keskival/recursive-self-improvement-suite
- **DOI:** 10.5281/zenodo.13207300

**Core Idea:** Current LLMs are trained imitatively and are penalized for behaving more intelligently than the training data. The hypothesis is that LLMs are only using a small part of their capacity because imitative tasks can't significantly surpass human level.

**Key Insight:** The AlphaGo analogy -- AlphaGo was first trained imitatively with grandmaster games, and only after the objective was swapped to a self-competitive objective did it significantly surpass human level.

**Task Categories:**
- Procedurally evaluated (chess) / LLM test case evaluated (programming) / LLM judge evaluated (negotiation)
- LLM assistant tasks / LLM agent tasks (social interaction, multi-step, open-world)

**Fine-tuning Approach:**
- Uses DPO (Direct Preference Optimization) for contrastive fine-tuning
- "UNLEASHED:" prefix tokens signal open-ended evaluation mode
- Interlaced with traditional tasks to prevent catastrophic forgetting
- Evaluates creativity and variability to combat mode collapse

**Relevance to our work:** The "objective swapping" insight is crucial. Our system is currently in "imitative mode" -- it responds to prompts. The next iteration needs an objective swap: from "respond well to prompts" to "generate interesting self-directed cognition." The DPO-based fine-tuning approach with the UNLEASHED prefix is a concrete mechanism for this.

**Mapping to phosphor-harness:** The system needs a mode switch. When in "unleashed" mode, the DMN generates tasks and challenges for itself rather than processing external inputs. The UNLEASHED prefix is a concrete mechanism: a special token or flag that signals the system to switch from reactive to generative cognition.

---

## 4. AUTONOMOUS AGENT ARCHITECTURES

### A Survey on Large Language Model based Autonomous Agents
- **Published:** Aug 2023 (arXiv:2308.11432)
- **Link:** https://arxiv.org/abs/2308.11432

**Core Framework:** Proposes a unified framework for LLM-based autonomous agents encompassing:
- **Profile:** Memory, identity, personality
- **Perception:** Processing external inputs
- **Action:** Planning, reasoning, tool use
- **Evolution:** Self-improvement and adaptation

**Relevance to our work:** Provides the taxonomic framework. Our current system is strong on perception and action but weak on evolution. The next iteration should focus on the evolution component.

**Mapping to phosphor-harness:** The current architecture maps to Profile (schemas), Perception (gatekeeper), and Action (memory retrieval). The missing piece is Evolution -- the system's ability to modify its own processing based on experience. This is what the work orders below will implement.

### Thought Management System for long-horizon, goal-driven LLM agents
- **Published:** 2025 (ScienceDirect)
- **Link:** https://www.sciencedirect.com/science/article/pii/S1877750325002170

**Core Idea:** Inspired by the human mind's ability to manage ~60,000 thoughts per day. TMS enables autonomous AI agents to execute long-horizon tasks by dynamically prioritizing goals, decomposing complex objectives into actionable tasks, and adapting strategies over extended periods.

**Mechanism:**
- Hierarchical goal management
- Dynamic prioritization
- Strategy adaptation over extended periods

**Relevance to our work:** This is what the DMN should be doing -- not just reflecting on a single question, but managing a hierarchy of self-directed goals and adapting strategies over time. The "thought management" framing suggests the system needs a way to prioritize and switch between different cognitive threads.

**Mapping to phosphor-harness:** The system needs a **Goal Hierarchy Manager** that allows the DMN to work on multiple self-directed objectives at different levels of abstraction simultaneously. This is distinct from the existing memory system -- it's a *cognitive thread manager* that prioritizes and switches between different types of self-directed cognition.

---

## 5. DEFAULT MODE NETWORK AND IDLE COGNITION

### Neuro-Inspired AI: Leveraging the Default Mode Network for Creativity, Memory Integration, and Self-Referential Processing
- **Published:** 2024 (ResearchGate)
- **Link:** https://www.researchgate.net/publication/385943988

**Core Idea:** Proposes a neuro-inspired AI architecture based on the brain's Default Mode Network (DMN). The DMN is active during rest and supports:
- Self-referential processing
- Memory consolidation
- Creative cognition
- Spontaneous thought generation

**Key Insight:** The DMN is not "doing nothing" during rest -- it's doing some of the most important cognitive work. It integrates memories, generates creative associations, and supports self-referential processing.

**Relevance to our work:** This is the biological justification for what we're building. The DMN in our system should be active during "downtime" (between prompts) and should be doing:
- Memory integration (connecting episodic memories into semantic knowledge)
- Creative association (generating novel connections between concepts)
- Self-referential processing (building and updating self-model)

The current DMN implementation converges because it's doing reflection without the creative association mechanism. It needs the "spontaneous thought generation" component -- the ability to make unexpected connections, not just evaluate the same question repeatedly.

**Mapping to phosphor-harness:** The DMN needs to be split into specialized subsystems (see Mechanism 6 below). The "spontaneous thought generation" component is the creative association engine -- it generates novel connections between concepts in the semantic store that wouldn't be found by simple retrieval.

### The architecture of the human default mode network explored through cytoarchitecture, wiring and signal flow
- **Published:** Jan 2025 (Nature Neuroscience)
- **Link:** https://www.nature.com/articles/s41593-024-01868-0

**Key Finding:** The DMN is cytoarchitecturally heterogeneous -- it contains regions receptive to input from multiple sources, supporting its role in integrating diverse information streams.

**Relevance to our work:** The biological DMN is not a single homogeneous network. It has specialized subsystems. Our DMN implementation should similarly have specialized components rather than a single reflection loop.

**Mapping to phosphor-harness:** This directly motivates the split of the DMN into specialized subsystems. The current single-loop DMN should become four specialized components: memory integration, creative association, self-model updating, and task generation.

---

## 6. SYNTHESIS: THE SIX MECHANISMS FOR SELF-DIRECTED BEHAVIOR

### Mechanism 1: Intrinsic Reward Signal (from CDE)
The system needs a measurable curiosity signal that is independent of external rewards. CDE's approach -- using perplexity and value variance as curiosity bonuses -- could be adapted so that the DMN generates reflections that are genuinely novel (high perplexity) rather than converging on the same answer.

**Implementation implication:** Add a novelty bonus to the DMN reflection generation. If a reflection is too similar to previous ones, penalize it. If it's genuinely novel, reward it.

**Phosphor-harness integration:** Extend the Gatekeeper's novelty score into a **Curiosity Signal** that feeds back into the DMN. The SchemaMatcher's similarity computation becomes multi-headed (multiple independent evaluation pathways) rather than a single word-overlap metric.

### Mechanism 2: Objective Swapping (from Recursive Self-Improvement Suite)
The system needs to switch from "imitative mode" (respond to prompts) to "open-ended mode" (generate self-directed cognition). The UNLEASHED prefix approach is a concrete mechanism for this.

**Implementation implication:** The DMN should have an "unleashed" mode where it generates tasks and challenges for itself, not just reflections on external prompts.

**Phosphor-harness integration:** Add a **Mode Controller** that can switch the system between reactive and generative cognition. The UNLEASHED flag is a concrete signal that triggers the switch.

### Mechanism 3: Archive-Based Open-Ended Exploration (from Darwin Godel Machine)
The system needs to maintain an archive of diverse self-modifications and explore multiple branches, not converge on a single answer.

**Implementation implication:** Instead of a single DMN reflection loop, maintain an archive of diverse cognitive states and explore multiple improvement paths in parallel.

**Phosphor-harness integration:** Extend the SemanticStore into an **Archive** that holds not just consolidated memories but diverse *configurations* of the memory system. The Consolidator explores multiple consolidation paths in parallel.

### Mechanism 4: Self-Generated Task Creation (from OMNI-EPIC)
The system needs to generate its own learning challenges, not wait for them. The "interestingness" model is key -- it needs to know what's worth exploring.

**Implementation implication:** The DMN should be generating its own tasks and evaluation criteria, not just processing external inputs.

**Phosphor-harness integration:** Add a **Task Generator** component that creates self-directed learning challenges. The **Interestingness Evaluator** scores potential tasks based on expected information gain.

### Mechanism 5: Hierarchical Goal Management (from TMS)
The system needs to manage multiple cognitive threads simultaneously, prioritizing and switching between them.

**Implementation implication:** The DMN should have a goal hierarchy that allows it to work on multiple self-directed objectives at different levels of abstraction.

**Phosphor-harness integration:** Add a **Goal Hierarchy Manager** that prioritizes and switches between different types of self-directed cognition.

### Mechanism 6: Specialized DMN Subsystems (from Nature Neuroscience)
The biological DMN is not homogeneous. Our implementation should similarly have specialized components for different types of self-directed cognition.

**Implementation implication:** Split the DMN into specialized subsystems: one for memory integration, one for creative association, one for self-model updating, one for task generation.

**Phosphor-harness integration:** Refactor the current single-loop DMN into four specialized subsystems that can operate independently and coordinate through the Goal Hierarchy Manager.

---

## 7. ARCHITECTURAL GAP ANALYSIS

### What phosphor-harness currently has:
| Component | Status | Role |
|-----------|--------|------|
| Gatekeeper | Implemented | Scores incoming context against schemas |
| EpisodicStore | Implemented | Holds recent high-fidelity memories |
| SemanticStore | Implemented | Holds consolidated memories with suppression |
| Consolidator | Implemented | Transfers memories between stores |
| SchemaMatcher | Implemented | Optimizes encoding based on schema matches |

### What phosphor-harness needs for self-directed behavior:
| Component | Status | Role | Source |
|-----------|--------|------|--------|
| CuriositySignal | Missing | Measures novelty of DMN reflections | CDE |
| ModeController | Missing | Switches between reactive and generative modes | RSISuite |
| CognitiveArchive | Missing | Holds diverse cognitive states in parallel | DGM |
| TaskGenerator | Missing | Creates self-directed learning challenges | OMNI-EPIC |
| InterestingnessEvaluator | Missing | Scores potential tasks by information gain | OMNI-EPIC |
| GoalHierarchyManager | Missing | Prioritizes and switches between cognitive threads | TMS |
| DMNSubsystems | Missing | Specialized components for different cognition types | Nature Neuroscience |

### Dependency graph:
```
CuriositySignal (foundation -- no dependencies)
    |
    v
ModeController (depends on CuriositySignal for mode switching criteria)
    |
    v
CognitiveArchive (depends on ModeController for archive exploration)
    |
    v
TaskGenerator (depends on CognitiveArchive for diverse task sources)
    |
    v
InterestingnessEvaluator (depends on TaskGenerator for task candidates)
    |
    v
GoalHierarchyManager (depends on InterestingnessEvaluator for prioritization)
    |
    v
DMNSubsystems (depends on GoalHierarchyManager for coordination)
```

---

## 8. RECOMMENDED READING ORDER

1. **Start with CDE** (arXiv:2509.09675) -- most directly relevant to making the system curious
2. **Then Godel Agent** (arXiv:2410.04444) -- the self-modification framework
3. **Then Darwin Godel Machine** (ICLR 2026) -- the open-ended exploration approach
4. **Then OMNI-EPIC** (arXiv:2405.15568) -- the task generation framework
5. **Then Recursive Self-Improvement Suite** (GitHub) -- the practical fine-tuning approach
6. **Then the DMN papers** (Nature Neuroscience, ResearchGate) -- the biological grounding

---

## 9. KEY QUOTE

From the Recursive Self-Improvement Suite README:

> "The current generation of LLMs are trained in an imitative fashion, the main task is auto-regressive text prediction for data written by humans. In this task, the model is effectively penalized if it behaves more intelligently than the behavior present in the training data. The hypothesis is that the current large language models are only using a small part of their capacity for intelligent behavior, because human-level [performance] can not be significantly surpassed with imitative tasks."

This is exactly the problem. The system is in imitative mode. The next iteration needs to swap the objective.

---

## 10. WORK ORDER PLAN

The following work orders will translate the six mechanisms into functional implementations inside phosphor-harness:

1. **WO-06: Curiosity Signal** -- Implement the intrinsic reward signal from CDE
2. **WO-07: Mode Controller** -- Implement the objective swapping mechanism from RSISuite
3. **WO-08: Cognitive Archive** -- Implement the archive-based exploration from DGM
4. **WO-09: Task Generator** -- Implement the self-generated task creation from OMNI-EPIC
5. **WO-10: Interestingness Evaluator** -- Implement the interestingness model from OMNI-EPIC
6. **WO-11: Goal Hierarchy Manager** -- Implement the hierarchical goal management from TMS
7. **WO-12: DMN Subsystems** -- Implement the specialized DMN components from Nature Neuroscience

Each work order will follow the same format as the existing work orders (01-05): objective, dependencies, specification reference, implementation requirements with TypeScript interfaces, test cases, and acceptance criteria.

---

*End of comprehensive research document.*