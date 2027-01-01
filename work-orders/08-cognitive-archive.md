# Work Order 08: Cognitive Archive Implementation

## Objective
Implement the CognitiveArchive that maintains diverse cognitive states in parallel, adapted from the Darwin Godel Machine's archive-based open-ended exploration approach. Instead of converging on a single answer, the system explores multiple improvement paths simultaneously.

## Dependencies
- Work Order 07 (Mode Controller) - for archive exploration in generative mode
- Work Order 04 (Semantic Store) - for consolidated memory inputs
- Work Order 03 (Consolidator) - for parallel consolidation paths

## Specification Reference
- Darwin Godel Machine: ICLR 2026 (Jeff Clune et al.)
- Research document: `research_self_directed_behavior.md` Section 6, Mechanism 3

## Implementation Requirements

### Input Contract
```typescript
interface CognitiveArchiveInput {
  currentCognitiveState: MemorySystemState;
  explorationDepth: number;      // How many branches to explore
  diversityThreshold: number;    // Minimum diversity between archive entries
}
```

### Output Contract
```typescript
interface CognitiveArchiveEntry {
  id: string;
  cognitiveState: MemorySystemState;
  fitnessScore: number;          // 0-1, how well this state performs
  diversityScore: number;        // 0-1, how different from other entries
  timestamp: number;
  parentEntryId?: string;        // For evolutionary tree tracking
}

interface CognitiveArchiveOutput {
  entries: CognitiveArchiveEntry[];
  selectedEntry: CognitiveArchiveEntry;
  explorationPath: string[];
}
```

### Algorithm Requirements
1. Maintain an archive of diverse cognitive states (not just memories)
2. Each entry represents a different configuration of the memory system
3. Sample entries from the archive for exploration
4. Evolve new entries by modifying existing ones (self-modification)
5. Track evolutionary tree through parentEntryId links
6. Select entries based on fitness and diversity scores
7. Prune archive when it exceeds capacity (keep most diverse + fittest)

### Integration Points
- **SemanticStore**: Archive entries contain consolidated memory configurations
- **Consolidator**: Parallel consolidation paths explore different branches
- **ModeController**: Archive exploration happens in generative mode

## Test Cases
- [ ] Archive maintains multiple diverse cognitive states
- [ ] Diversity score correctly measures difference between entries
- [ ] Evolutionary tree tracking works through parentEntryId
- [ ] Archive pruning keeps most diverse and fittest entries
- [ ] Selection algorithm balances exploration and exploitation

## Acceptance Criteria
- CognitiveArchive maintains diverse cognitive states in parallel
- Diversity scores are meaningful and differentiate entries
- Evolutionary tree tracking is functional
- Archive pruning preserves diversity