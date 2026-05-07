import json
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict


@dataclass
class PromptInput:
    task_goal: str = ""
    context: str = ""
    constraints: List[str] = field(default_factory=list)
    expected_output_format: str = ""
    original_text: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptInput':
        return cls(
            task_goal=data.get('task_goal', ''),
            context=data.get('context', ''),
            constraints=data.get('constraints', []),
            expected_output_format=data.get('expected_output_format', ''),
            original_text=data.get('original_text', '')
        )


@dataclass
class DimensionScore:
    dimension: str
    score: float
    max_score: float
    weight: float
    issues: List[str]
    description: str
    severity: str


@dataclass
class EvaluationResult:
    total_score: float
    max_total_score: float
    quality_level: str
    dimension_scores: List[DimensionScore]
    issues: List[Dict[str, Any]]
    suggestions: List[str]
    rewritten_prompt: str
    original_prompt_input: PromptInput
    structure_analysis: Dict[str, Any]


class PromptEvaluator:
    DIMENSION_CONFIG = {
        'task_goal': {
            'name': '任务目标清晰度',
            'weight': 25,
            'max_score': 25,
            'critical': False
        },
        'context': {
            'name': '上下文充分性',
            'weight': 20,
            'max_score': 20,
            'critical': False
        },
        'constraints': {
            'name': '约束条件有效性',
            'weight': 20,
            'max_score': 20,
            'critical': True
        },
        'output_format': {
            'name': '输出格式完整性',
            'weight': 20,
            'max_score': 20,
            'critical': True
        },
        'scope': {
            'name': '任务范围可管理性',
            'weight': 10,
            'max_score': 10,
            'critical': False
        },
        'clarity': {
            'name': '表述清晰度',
            'weight': 5,
            'max_score': 5,
            'critical': False
        }
    }
    
    CRITICAL_PENALTY = 0.5
    
    def __init__(self):
        self.detectors = {}
    
    def register_detector(self, name: str, detector):
        self.detectors[name] = detector
    
    def parse_prompt(self, prompt: str) -> PromptInput:
        result = PromptInput(original_text=prompt)
        
        lines = prompt.split('\n')
        current_section = None
        
        md_section_markers = {
            'task_goal': ['## 任务目标', '## 目标'],
            'context': ['## 上下文', '## 背景'],
            'constraints': ['## 约束条件', '## 约束'],
            'expected_output_format': ['## 输出格式', '## 期望输出']
        }
        
        plain_section_markers = {
            'task_goal': ['任务目标：', '目标：', '任务目标:', '目标:'],
            'context': ['上下文：', '背景：', '上下文:', '背景:'],
            'constraints': ['约束条件：', '约束：', '约束条件:', '约束:'],
            'expected_output_format': ['输出格式：', '期望输出：', '输出格式:', '期望输出:']
        }
        
        def is_section_header(line: str) -> tuple:
            line_lower = line.lower()
            line_stripped = line.strip()
            
            for section, markers in md_section_markers.items():
                for marker in markers:
                    if line_lower == marker.lower() or line_lower.startswith(marker.lower() + ' ') or \
                       line_lower.startswith(marker.lower() + '：') or line_lower.startswith(marker.lower() + ':'):
                        return (True, section, line_stripped)
            
            for section, markers in plain_section_markers.items():
                for marker in markers:
                    if line_lower.startswith(marker.lower()):
                        return (True, section, line_stripped)
            
            return (False, None, line_stripped)
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            is_header, section, header_line = is_section_header(line_stripped)
            
            if is_header:
                current_section = section
                
                colon_pos = header_line.find('：')
                if colon_pos == -1:
                    colon_pos = header_line.find(':')
                
                if colon_pos != -1 and colon_pos < len(header_line) - 1:
                    content = header_line[colon_pos + 1:].strip()
                    if content:
                        if section == 'constraints':
                            result.constraints.append(content)
                        elif section == 'task_goal':
                            result.task_goal = content
                        elif section == 'context':
                            result.context = content
                        elif section == 'expected_output_format':
                            result.expected_output_format = content
                continue
            
            if current_section:
                if current_section == 'task_goal':
                    if result.task_goal:
                        result.task_goal += ' ' + line_stripped
                    else:
                        result.task_goal = line_stripped
                elif current_section == 'context':
                    if result.context:
                        result.context += ' ' + line_stripped
                    else:
                        result.context = line_stripped
                elif current_section == 'constraints':
                    if line_stripped.startswith('-') or line_stripped.startswith('•') or line_stripped.startswith('*'):
                        result.constraints.append(line_stripped[1:].strip())
                    else:
                        if result.constraints and len(result.constraints[-1]) < 100:
                            result.constraints[-1] += ' ' + line_stripped
                        else:
                            result.constraints.append(line_stripped)
                elif current_section == 'expected_output_format':
                    if result.expected_output_format:
                        result.expected_output_format += ' ' + line_stripped
                    else:
                        result.expected_output_format = line_stripped
        
        if not result.task_goal and not result.context and not result.constraints and not result.expected_output_format:
            if prompt.strip():
                result.task_goal = prompt.strip()
        
        return result
    
    def evaluate(
        self, 
        prompt_input: Union[str, PromptInput, Dict[str, Any]]
    ) -> EvaluationResult:
        if isinstance(prompt_input, str):
            prompt_input = self.parse_prompt(prompt_input)
        elif isinstance(prompt_input, dict):
            prompt_input = PromptInput.from_dict(prompt_input)
        
        all_issues = []
        dimension_scores = []
        total_weighted_score = 0.0
        total_max_score = 0.0
        has_critical_failure = False
        
        for dimension, config in self.DIMENSION_CONFIG.items():
            detector = self.detectors.get(dimension)
            if detector:
                result = detector.detect(prompt_input)
                score = result['score'] * config['max_score']
                issues = result.get('issues', [])
                severity = result.get('severity', 'low')
                
                if config['critical'] and score < config['max_score'] * 0.3:
                    has_critical_failure = True
                
                dimension_score = DimensionScore(
                    dimension=dimension,
                    score=round(score, 1),
                    max_score=config['max_score'],
                    weight=config['weight'],
                    issues=issues,
                    description=config['name'],
                    severity=severity
                )
                dimension_scores.append(dimension_score)
                total_weighted_score += score
                total_max_score += config['max_score']
                
                if issues:
                    all_issues.append({
                        'dimension': dimension,
                        'name': config['name'],
                        'severity': severity,
                        'issues': issues,
                        'score': score,
                        'max_score': config['max_score']
                    })
            else:
                full_score = config['max_score']
                dimension_scores.append(DimensionScore(
                    dimension=dimension,
                    score=full_score,
                    max_score=config['max_score'],
                    weight=config['weight'],
                    issues=[],
                    description=config['name'],
                    severity='low'
                ))
                total_weighted_score += full_score
                total_max_score += config['max_score']
        
        if has_critical_failure:
            total_weighted_score *= self.CRITICAL_PENALTY
        
        total_score = round(total_weighted_score, 1)
        quality_level = self._get_quality_level(total_score, total_max_score)
        
        suggestions = self._generate_suggestions(all_issues, prompt_input)
        rewritten_prompt = self._generate_rewritten_prompt(prompt_input, all_issues)
        
        structure_analysis = {
            'has_task_goal': bool(prompt_input.task_goal and prompt_input.task_goal.strip()),
            'has_context': bool(prompt_input.context and prompt_input.context.strip()),
            'has_constraints': bool(prompt_input.constraints),
            'has_output_format': bool(prompt_input.expected_output_format and prompt_input.expected_output_format.strip()),
            'sections': {
                'task_goal': prompt_input.task_goal,
                'context': prompt_input.context,
                'constraints': prompt_input.constraints,
                'expected_output_format': prompt_input.expected_output_format
            }
        }
        
        return EvaluationResult(
            total_score=total_score,
            max_total_score=total_max_score,
            quality_level=quality_level,
            dimension_scores=dimension_scores,
            issues=all_issues,
            suggestions=suggestions,
            rewritten_prompt=rewritten_prompt,
            original_prompt_input=prompt_input,
            structure_analysis=structure_analysis
        )
    
    def _get_quality_level(self, score: float, max_score: float) -> str:
        percentage = (score / max_score) * 100 if max_score > 0 else 0
        
        if percentage >= 85:
            return '优秀'
        elif percentage >= 70:
            return '良好'
        elif percentage >= 50:
            return '一般'
        elif percentage >= 30:
            return '较差'
        else:
            return '极差'
    
    def _generate_suggestions(
        self, 
        issues: List[Dict[str, Any]], 
        prompt_input: PromptInput
    ) -> List[str]:
        suggestions = []
        
        dimension_suggestions = {
            'task_goal': [
                '请明确任务目标，使用具体的动作动词（如：生成、创建、编写、翻译、总结、分析等）',
                '添加任务完成的标准或预期结果描述',
                '避免使用模糊表述（如："写点东西"、"处理一下"等）'
            ],
            'context': [
                '请补充任务的背景信息和上下文',
                '说明任务的目的和使用场景',
                '提供相关的历史信息或现状描述'
            ],
            'constraints': [
                '请检查约束条件，确保它们之间没有冲突',
                '使用更精确的语言描述约束条件',
                '明确列出所有需要处理的项，避免使用"等"、"等等"等模糊限定词'
            ],
            'output_format': [
                '请明确指定期望的输出格式（如：JSON、表格、列表、步骤等）',
                '提供输出格式的具体示例',
                '说明输出的结构和字段要求'
            ],
            'scope': [
                '请缩小任务范围，将其分解为更具体的子任务',
                '明确任务的边界和限制条件',
                '使用范围限定词（如："仅"、"只"、"主要"等）'
            ],
            'clarity': [
                '请使用更精确、无歧义的语言',
                '定义可能有多种解释的术语',
                '减少代词的使用，明确指代对象',
                '避免使用多重否定，使用肯定表述'
            ]
        }
        
        for issue in issues:
            dimension = issue.get('dimension')
            if dimension in dimension_suggestions:
                for suggestion in dimension_suggestions[dimension]:
                    if suggestion not in suggestions:
                        suggestions.append(suggestion)
        
        if not prompt_input.task_goal or not prompt_input.task_goal.strip():
            suggestions.append('【关键缺失】请添加明确的任务目标')
        
        if not prompt_input.expected_output_format or not prompt_input.expected_output_format.strip():
            suggestions.append('【关键缺失】请指定期望的输出格式')
        
        return suggestions
    
    def _generate_rewritten_prompt(
        self, 
        prompt_input: PromptInput, 
        issues: List[Dict[str, Any]]
    ) -> str:
        parts = []
        
        issue_dimensions = {i.get('dimension') for i in issues}
        
        parts.append(self._rewrite_task_goal(prompt_input.task_goal, 'task_goal' in issue_dimensions))
        
        parts.append(self._rewrite_context(prompt_input.context, 'context' in issue_dimensions))
        
        parts.append(self._rewrite_constraints(prompt_input.constraints, 'constraints' in issue_dimensions))
        
        parts.append(self._rewrite_output_format(
            prompt_input.expected_output_format, 
            'output_format' in issue_dimensions
        ))
        
        return "\n\n".join([p for p in parts if p.strip()])
    
    def _rewrite_task_goal(self, task_goal: str, has_issue: bool) -> str:
        if not task_goal or not task_goal.strip():
            return '''## 任务目标
[请在此处明确任务目标]

【示例】：请将以下英文技术文档翻译成中文，要求保持技术术语的准确性，翻译后的内容要通顺自然，符合中文技术文档的表达习惯。'''
        
        if has_issue:
            vague_phrases = ['写点东西', '做点什么', '处理一下', '帮忙看看', 
                           '分析一下', '了解一下', '研究一下', '探讨一下']
            
            for phrase in vague_phrases:
                if phrase in task_goal:
                    task_goal = task_goal.replace(
                        phrase, 
                        f"完成特定任务【原表述'{phrase}'过于模糊，建议替换为：生成、创建、编写、翻译、总结、分析等具体动作】"
                    )
            
            action_verbs = ['生成', '创建', '编写', '翻译', '总结', '分析', 
                          '比较', '评估', '设计', '实现', '修复', '优化']
            has_action = any(verb in task_goal for verb in action_verbs)
            
            if not has_action:
                task_goal = f"【建议】添加明确的动作动词\n\n{task_goal}"
            
            return f'''## 任务目标
{task_goal}

【优化建议】：
- 使用具体的动作动词描述任务
- 明确任务完成的标准
- 说明任务的预期结果'''
        
        return f"## 任务目标\n{task_goal}"
    
    def _rewrite_context(self, context: str, has_issue: bool) -> str:
        if not context or not context.strip():
            return '''## 上下文
[请在此处补充任务的背景信息和上下文]

【建议包含】：
- 任务的目的和使用场景
- 相关的历史信息或现状
- 任务的前提条件和假设
- 目标用户或受众描述'''
        
        if has_issue:
            return f'''## 上下文
{context}

【优化建议】：
- 补充更多背景细节
- 说明任务的使用场景
- 描述相关的历史信息'''
        
        return f"## 上下文\n{context}"
    
    def _rewrite_constraints(self, constraints: List[str], has_issue: bool) -> str:
        if not constraints:
            return '''## 约束条件
[请在此处列出任务的约束条件]

【示例】：
- 必须使用中文回复
- 回复长度控制在200字以内
- 保持原有的数据结构不变
- 不要添加原文中没有的信息'''
        
        processed_constraints = []
        has_vague = False
        has_short = False
        
        for constraint in constraints:
            if '等' in constraint or '等等' in constraint:
                processed_constraints.append(f"- {constraint} 【建议：明确列出所有项，避免使用'等'】")
                has_vague = True
            elif len(constraint.split()) < 4:
                processed_constraints.append(f"- {constraint} 【建议：更详细描述】")
                has_short = True
            else:
                processed_constraints.append(f"- {constraint}")
        
        constraints_str = "\n".join(processed_constraints)
        
        if has_issue or has_vague or has_short:
            suggestion = "\n\n【优化建议】：\n"
            if has_vague:
                suggestion += "- 避免使用'等'、'等等'等模糊限定词，明确列出所有项\n"
            if has_short:
                suggestion += "- 约束条件描述应更详细具体\n"
            suggestion += "- 检查约束条件之间是否存在冲突"
            
            return f"## 约束条件\n{constraints_str}{suggestion}"
        
        return f"## 约束条件\n{constraints_str}"
    
    def _rewrite_output_format(self, output_format: str, has_issue: bool) -> str:
        if not output_format or not output_format.strip():
            return '''## 输出格式
[请在此处指定期望的输出格式]

【常用格式示例】：

1. JSON 格式：
```json
{
  "字段1": "值1",
  "字段2": "值2"
}
```

2. Markdown 表格：
| 列1 | 列2 | 列3 |
|-----|-----|-----|
| 值1 | 值2 | 值3 |

3. 编号步骤列表：
1. 第一步：...
2. 第二步：...
3. 第三步：...

4. 键值对形式：
- 关键字1: 描述1
- 关键字2: 描述2'''
        
        format_types = ['JSON', '表格', '列表', '步骤', 'Markdown', 
                       'YAML', 'XML', 'CSV', '段落', '大纲', '代码']
        has_format_type = any(fmt.lower() in output_format.lower() for fmt in format_types)
        has_example = '例如' in output_format or '示例' in output_format or '```' in output_format
        
        if has_issue or not has_format_type or not has_example:
            suggestions = []
            if not has_format_type:
                suggestions.append("- 明确指定格式类型（如：JSON、表格、列表等）")
            if not has_example:
                suggestions.append("- 添加具体的输出格式示例")
            
            suggestions_str = "\n".join(suggestions)
            
            return f'''## 输出格式
{output_format}

【优化建议】：
{suggestions_str}

【示例参考】：
- JSON 格式：使用 ```json 代码块展示结构
- 表格格式：使用 Markdown 表格语法
- 列表格式：使用编号或项目符号'''
        
        return f"## 输出格式\n{output_format}"
    
    def evaluate_batch(
        self, 
        prompts: List[Union[str, PromptInput, Dict[str, Any]]]
    ) -> List[EvaluationResult]:
        return [self.evaluate(prompt) for prompt in prompts]
