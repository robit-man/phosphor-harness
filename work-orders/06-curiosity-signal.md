# Work Order 06: Curiosity Signal Implementation

## Objective
Implement the intrinsic reward signal (CuriositySignal) that measures novelty of DMN reflections, adapted from CDE's perplexity-based curiosity bonus. This replaces the current binary novelty score with a continuous, rewardable signal that penalizes convergence and rewards genuine novelty.

## Dependencies
- Work Order 01 (Gatekeeper) - for existing novelty score computation
- Work Order 05 (Schema Matcher) - for multi-headed similarity computation

## Specification Reference
- CDE paper: arXiv:2509.09675 (ICLR 2026)
- Research document: `research_self_directed_behavior.md` Section 6, Mechanism 1

## Implementation Requirements

### Input Contract
```typescript
interface CuriosityInput {
  reflection: string;           // The DMN-generated reflection
  previousReflections: string[]; // History of recent reflections
  currentSchemas: Schema[];     // Current schema inventory
}
```

### Output Contract
```typescript
interface CuriosityOutput {
  noveltyScore: number;         // 0-1, higher = more novel
  perplexityBonus: number;      // 0-1, from perplexity computation
  valueVariance: number;        // 0-1, from multi-head evaluation variance
  combinedReward: number;       // Weighted combination of above signals
  reasoning: string;            // Explanation of curiosity assessment
}
```

### Algorithm Requirements
1. Compute perplexity of the reflection relative to previous reflections (actor-wise curiosity signal from CDE)
2. Compute variance across multiple independent evaluation pathways (critic-wise curiosity signal from CDE)
3. Combine signals into a single curiosity reward
4. Penalize reflections that are too similar to previous ones (convergence penalty)
5. Reward reflections that are genuinely novel (exploration bonus)
6. Return combined reward with reasoning

### Integration Points
- **Gatekeeper**: The novelty score from Gatekeeper.evaluate() feeds into CuriositySignal as a baseline
- **SchemaMatcher**: Multi-headed similarity computation replaces single word-overlap metric
- **DMN**: CuriositySignal rewards novel reflections during downtime cognition cycles

## Test Cases
- [ ] Identical reflection repeated → low novelty score, high convergence penalty
- [ ] Genuinely novel reflection → high novelty score, high exploration bonus
- [ ] Reflection with moderate novelty → middle-range combined reward
- [ ] Multi-head variance computation produces meaningful spread
- [ ] Convergence penalty increases with repetition count

## Acceptance Criteria
- CuriositySignal correctly measures novelty relative to history
- Combined reward reflects both perplexity and value variance
- Convergence is penalized, exploration is rewarded
- Integration with Gatekeeper and SchemaMatcher is functional