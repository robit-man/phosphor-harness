# Work Order 09: Task Generator Implementation

## Objective
Implement the TaskGenerator that creates self-directed learning challenges, adapted from OMNI-EPIC's approach of using foundation models to autonomously generate code specifying the next learnable and interesting tasks.

## Dependencies
- Work Order 08 (Cognitive Archive) - for diverse task sources
- Work Order 10 (Interestingness Evaluator) - for task scoring
- Work Order 07 (Mode Controller) - for generative mode activation

## Specification Reference
- OMNI-EPIC: arXiv:2405.15568 (ICLR 2025, Jeff Clune et al.)
- Research document: `research_self_directed_behavior.md` Section 6, Mechanism 4

## Implementation Requirements

### Input Contract
```typescript
interface TaskGeneratorInput {
  currentKnowledgeState: MemorySystemState;
  archiveEntries: CognitiveArchiveEntry[];
  difficultyTarget: number;      // 0-1, target difficulty level
  creativityBudget: number;      // How many novel tasks to generate
}
```

### Output Contract
```typescript
interface GeneratedTask {
  id: string;
  description: string;           // Natural language task description
  evaluationCriteria: string;    // How to evaluate success
  difficultyEstimate: number;    // 0-1, estimated difficulty
  sourceArchiveEntry?: string;  // Which archive entry inspired this task
  timestamp: number;
}

interface TaskGeneratorOutput {
  tasks: GeneratedTask[];
  generationReasoning: string;
}
```

### Algorithm Requirements
1. Generate tasks that are of suitable difficulty (not too easy or difficult)
2. Adapt task difficulty to the system's current skill level (from archive fitness scores)
3. Generate both the task environment and evaluation criteria (code-generation approach)
4. Draw inspiration from diverse archive entries for task sources
5. Ensure generated tasks are genuinely novel (not recombining existing knowledge)
6. Track task generation history to avoid repetition

### Integration Points
- **CognitiveArchive**: Archive entries provide diverse sources for task inspiration
- **InterestingnessEvaluator**: Scores generated tasks by expected information gain
- **ModeController**: Task generation happens in generative mode

## Test Cases
- [ ] TaskGenerator creates tasks of appropriate difficulty
- [ ] Generated tasks are genuinely novel (not recombining existing knowledge)
- [ ] Task difficulty adapts to current skill level
- [ ] Evaluation criteria are coherent and measurable
- [ ] Task generation history prevents repetition

## Acceptance Criteria
- TaskGenerator creates suitable self-directed learning challenges
- Generated tasks are appropriately difficult
- Evaluation criteria are coherent
- Integration with CognitiveArchive and InterestingnessEvaluator is functional