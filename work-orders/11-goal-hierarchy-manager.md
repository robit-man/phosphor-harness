# Work Order 11: Goal Hierarchy Manager Implementation

## Objective
Implement the GoalHierarchyManager that allows the DMN to work on multiple self-directed objectives at different levels of abstraction simultaneously, adapted from the Thought Management System (TMS) paper's hierarchical goal management approach.

## Dependencies
- Work Order 10 (Interestingness Evaluator) - for task prioritization
- Work Order 07 (Mode Controller) - for mode-aware goal management
- Work Order 08 (Cognitive Archive) - for archive-aware goal tracking

## Specification Reference
- TMS paper: ScienceDirect 2025 (S1877750325002170)
- Research document: `research_self_directed_behavior.md` Section 6, Mechanism 5

## Implementation Requirements

### Input Contract
```typescript
interface GoalHierarchyInput {
  activeGoals: Goal[];
  currentCognitiveState: MemorySystemState;
  priorityWeights: Record<string, number>;
}

interface Goal {
  id: string;
  description: string;
  abstractionLevel: 'concrete' | 'intermediate' | 'abstract';
  parentGoalId?: string;        // For hierarchical decomposition
  progress: number;             // 0-1
  priority: number;             // 0-1
  timestamp: number;
}
```

### Output Contract
```typescript
interface GoalHierarchyOutput {
  activeGoal: Goal;             // Currently prioritized goal
  goalTree: Goal[];            // Full hierarchical goal structure
  switchingReason: string;      // Why this goal is prioritized
  hierarchyState: 'stable' | 'rebalancing' | 'converged';
}
```

### Algorithm Requirements
1. Manage multiple cognitive threads simultaneously at different abstraction levels
2. Dynamically prioritize goals based on progress, priority, and information gain
3. Decompose abstract goals into concrete sub-goals
4. Switch between goals based on priority and progress
5. Track hierarchical relationships through parentGoalId links
6. Rebalance hierarchy when goals converge or become stale
7. Prevent goal oscillation (hysteresis to avoid rapid switching)

### Integration Points
- **InterestingnessEvaluator**: Uses interestingness scores for goal prioritization
- **ModeController**: Goal management is mode-aware (different goals in reactive vs generative mode)
- **CognitiveArchive**: Archive entries inform goal hierarchy structure

## Test Cases
- [ ] GoalHierarchyManager correctly prioritizes multiple goals
- [ ] Hierarchical decomposition works (abstract → concrete)
- [ ] Goal switching is based on priority and progress
- [ ] Hysteresis prevents rapid goal oscillation
- [ ] Hierarchy rebalancing occurs when goals converge

## Acceptance Criteria
- GoalHierarchyManager correctly manages multiple cognitive threads
- Hierarchical goal structure is maintained
- Goal switching is priority-based and stable
- Integration with InterestingnessEvaluator and ModeController is functional