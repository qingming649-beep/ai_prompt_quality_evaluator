import re
from typing import Dict, List, Any, Optional, Tuple
from evaluator import PromptInput


class IntelligentRewriter:
    ACTION_VERBS = [
        '生成', '创建', '编写', '翻译', '总结', '分析',
        '比较', '评估', '设计', '实现', '修复', '优化',
        '重构', '测试', '调试', '解释', '说明', '描述'
    ]
    
    VAGUE_PHRASES = {
        '写点东西': '生成相关内容',
        '做点什么': '完成指定任务',
        '处理一下': '进行相应处理',
        '帮忙看看': '进行分析评估',
        '分析一下': '进行详细分析',
        '了解一下': '进行深入了解',
        '研究一下': '进行系统研究',
        '探讨一下': '进行深入探讨'
    }
    
    OUTPUT_FORMAT_EXAMPLES = {
        'json': '''```json
{
  "结果": "示例值",
  "分析": "详细说明",
  "建议": "具体建议"
}
```''',
        '表格': '''| 列名1 | 列名2 | 列名3 |
|-------|-------|-------|
| 值1   | 值2   | 值3   |''',
        '列表': '''- 第一项：详细描述
- 第二项：详细描述
- 第三项：详细描述''',
        '步骤': '''1. 第一步：执行...
2. 第二步：执行...
3. 第三步：执行...''',
        'markdown': '''## 标题

### 子标题

正文内容

**强调内容**''',
        '键值对': '''- 关键字1: 详细描述
- 关键字2: 详细描述
- 关键字3: 详细描述'''
    }
    
    def __init__(self):
        pass
    
    def rewrite(
        self, 
        prompt_input: PromptInput, 
        issues: List[Dict[str, Any]]
    ) -> str:
        issue_map = {i.get('dimension'): i for i in issues}
        
        parts = []
        
        task_goal_part, goal_issues = self._rewrite_task_goal(
            prompt_input.task_goal, 
            issue_map.get('task_goal')
        )
        parts.append(task_goal_part)
        
        context_part, context_issues = self._rewrite_context(
            prompt_input.context, 
            issue_map.get('context')
        )
        parts.append(context_part)
        
        constraints_part, constraint_issues = self._rewrite_constraints(
            prompt_input.constraints, 
            issue_map.get('constraints')
        )
        parts.append(constraints_part)
        
        output_format_part, format_issues = self._rewrite_output_format(
            prompt_input.expected_output_format, 
            issue_map.get('output_format')
        )
        parts.append(output_format_part)
        
        if issue_map.get('scope') or issue_map.get('clarity'):
            additional_notes = self._generate_additional_notes(
                issue_map.get('scope'), 
                issue_map.get('clarity')
            )
            if additional_notes:
                parts.append(additional_notes)
        
        rewritten = "\n\n".join([p for p in parts if p.strip()])
        
        return rewritten
    
    def _rewrite_task_goal(
        self, 
        task_goal: str, 
        issue: Optional[Dict[str, Any]]
    ) -> Tuple[str, bool]:
        has_issues = bool(issue and issue.get('issues'))
        
        if not task_goal or not task_goal.strip():
            return ('''## 任务目标
[⚠️ 缺失] 请明确指定任务目标

【建议内容】：
请使用以下结构描述任务目标：
1. 动作动词（如：生成、创建、编写、翻译、总结、分析等）
2. 具体对象（如：文档、代码、数据、报告等）
3. 预期结果（如：保持准确性、符合中文表达习惯等）

【示例】：
请将以下英文技术文档翻译成中文，要求保持技术术语的准确性，翻译后的内容要通顺自然，符合中文技术文档的表达习惯。''', True)
        
        rewritten_goal = task_goal
        suggestions = []
        
        for vague, replacement in self.VAGUE_PHRASES.items():
            if vague in rewritten_goal:
                rewritten_goal = rewritten_goal.replace(
                    vague, 
                    f"{replacement}【原表述'{vague}'建议替换为更具体的动作】"
                )
                suggestions.append(f"将模糊表述'{vague}'替换为更具体的描述")
        
        has_action_verb = any(verb in rewritten_goal for verb in self.ACTION_VERBS)
        if not has_action_verb:
            suggestions.append("添加明确的动作动词（如：生成、创建、编写、翻译、总结、分析等）")
        
        word_count = len(rewritten_goal.strip().split())
        if word_count < 8:
            suggestions.append("补充更多细节，建议至少8个词以上")
        
        if suggestions:
            suggestion_str = "\n".join([f"- {s}" for s in suggestions])
            return (f'''## 任务目标
{rewritten_goal}

【优化建议】：
{suggestion_str}''', True)
        
        return (f"## 任务目标\n{rewritten_goal}", False)
    
    def _rewrite_context(
        self, 
        context: str, 
        issue: Optional[Dict[str, Any]]
    ) -> Tuple[str, bool]:
        has_issues = bool(issue and issue.get('issues'))
        
        if not context or not context.strip():
            return ('''## 上下文
[⚠️ 缺失] 请补充任务的背景信息和上下文

【建议包含】：
1. 任务背景：为什么需要完成这个任务？
2. 使用场景：这个任务将在什么场景下使用？
3. 目标用户：谁是最终用户或受众？
4. 相关信息：任何有助于理解任务的历史数据或现状

【示例】：
这是一份关于人工智能模型训练的技术文档，目标读者是具备一定技术背景的开发人员。文档内容涉及深度学习、神经网络、反向传播等专业概念。我们需要将其翻译成中文，用于内部技术培训材料。''', True)
        
        suggestions = []
        sentences = self._count_sentences(context)
        word_count = len(context.strip().split())
        
        if sentences < 2:
            suggestions.append(f"上下文描述过于简短（仅{sentences}句），建议至少2句以上")
        
        if word_count < 15:
            suggestions.append(f"上下文信息不够详细（仅{word_count}词），建议补充更多背景细节")
        
        has_purpose = '目的' in context or '目标' in context or '为什么' in context
        has_scenario = '场景' in context or '情况' in context or '环境' in context
        
        if not has_purpose:
            suggestions.append("建议补充任务的目的说明")
        
        if not has_scenario:
            suggestions.append("建议说明任务的使用场景")
        
        if suggestions:
            suggestion_str = "\n".join([f"- {s}" for s in suggestions])
            return (f'''## 上下文
{context}

【优化建议】：
{suggestion_str}''', True)
        
        return (f"## 上下文\n{context}", False)
    
    def _rewrite_constraints(
        self, 
        constraints: List[str], 
        issue: Optional[Dict[str, Any]]
    ) -> Tuple[str, bool]:
        has_issues = bool(issue and issue.get('issues'))
        
        if not constraints:
            return ('''## 约束条件
[⚠️ 缺失] 请明确列出任务的约束条件

【建议内容】：
约束条件应包含以下方面：
1. 语言要求：如"必须使用中文"、"代码使用Python"等
2. 长度限制：如"不超过200字"、"控制在300-500字"等
3. 格式要求：如"保持原结构"、"不要添加额外内容"等
4. 风格要求：如"正式严谨"、"简洁明了"等

【示例】：
- 必须使用中文回复
- 回复长度控制在200-300字
- 保持原有的数据结构不变
- 不要添加原文中没有的信息
- 技术术语保持英文原词''', True)
        
        processed_constraints = []
        suggestions = []
        has_conflicts = False
        has_vague = False
        
        for i, constraint in enumerate(constraints, 1):
            processed = constraint
            
            if '等' in constraint or '等等' in constraint:
                processed = f"{constraint} ⚠️ 【建议：明确列出所有项，避免使用'等'】"
                has_vague = True
            
            word_count = len(constraint.strip().split())
            if word_count < 4:
                processed = f"{constraint} ⚠️ 【建议：更详细描述】"
                has_vague = True
            
            if '可能' in constraint or '大概' in constraint or '也许' in constraint:
                processed = f"{constraint} ⚠️ 【建议：使用肯定表述】"
                has_vague = True
            
            processed_constraints.append(f"- {processed}")
        
        constraint_text = ' '.join(constraints).lower()
        
        conflict_patterns = [
            (r'必须.*?中文|使用.*?中文', r'必须.*?英文|使用.*?英文'),
            (r'必须.*?简短|控制在.*?字', r'详细.*?描述|至少.*?字'),
            (r'不要.*?修改|保持.*?不变', r'请修改|修改.*?内容'),
        ]
        
        for pattern1, pattern2 in conflict_patterns:
            if re.search(pattern1, constraint_text) and re.search(pattern2, constraint_text):
                has_conflicts = True
                break
        
        if has_conflicts:
            suggestions.append("【严重】检测到约束条件存在冲突，请检查并修正")
        
        if has_vague:
            suggestions.append("部分约束条件描述不够明确，建议优化")
        
        constraints_str = "\n".join(processed_constraints)
        
        if suggestions:
            suggestion_str = "\n".join([f"- {s}" for s in suggestions])
            return (f'''## 约束条件
{constraints_str}

【优化建议】：
{suggestion_str}''', True)
        
        return (f"## 约束条件\n{constraints_str}", False)
    
    def _rewrite_output_format(
        self, 
        output_format: str, 
        issue: Optional[Dict[str, Any]]
    ) -> Tuple[str, bool]:
        has_issues = bool(issue and issue.get('issues'))
        
        if not output_format or not output_format.strip():
            return ('''## 输出格式
[⚠️ 严重缺失] 请明确指定期望的输出格式

【常用格式选择】：

1. JSON 格式
   适用场景：结构化数据、API 响应、配置文件
   示例：
```json
{
  "状态": "成功",
  "结果": "详细内容",
  "建议": ["建议1", "建议2"]
}
```

2. Markdown 表格
   适用场景：对比分析、数据展示
   示例：
| 项目 | 评分 | 说明 |
|------|------|------|
| 项目A | 85分 | 表现良好 |
| 项目B | 92分 | 表现优秀 |

3. 编号步骤列表
   适用场景：操作指南、流程说明
   示例：
1. 第一步：准备工作...
2. 第二步：执行操作...
3. 第三步：验证结果...

4. 项目符号列表
   适用场景：要点列举、建议汇总
   示例：
- 要点1：详细说明
- 要点2：详细说明
- 要点3：详细说明

5. 段落文本
   适用场景：文章、报告、描述性内容
   示例：
本文主要介绍了...首先...其次...最后...

【建议】：
请根据任务类型选择合适的输出格式，并提供具体示例。''', True)
        
        rewritten = output_format
        suggestions = []
        
        format_types = ['json', '表格', '列表', '步骤', 'markdown', 
                       'yaml', 'xml', 'csv', '代码', '键值对']
        
        has_specific_format = any(fmt.lower() in rewritten.lower() for fmt in format_types)
        has_example = '例如' in rewritten or '示例' in rewritten or '```' in rewritten
        
        if not has_specific_format:
            suggestions.append("【重要】请明确指定具体的格式类型（如：JSON、表格、列表、步骤等）")
        
        if not has_example:
            suggestions.append("【建议】提供输出格式的具体示例")
        
        if '等' in rewritten or '等等' in rewritten:
            suggestions.append("【建议】避免使用'等'等模糊限定词，明确指定格式")
        
        if suggestions or has_issues:
            suggestion_str = "\n".join([f"- {s}" for s in suggestions]) if suggestions else ""
            
            example_section = self._generate_format_example(rewritten)
            
            if suggestion_str and example_section:
                return (f'''## 输出格式
{rewritten}

【优化建议】：
{suggestion_str}

【示例参考】：
{example_section}''', True)
            elif example_section:
                return (f'''## 输出格式
{rewritten}

【示例参考】：
{example_section}''', True)
        
        return (f"## 输出格式\n{rewritten}", False)
    
    def _generate_format_example(self, output_format: str) -> str:
        format_lower = output_format.lower()
        
        if 'json' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['json']
        elif '表格' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['表格']
        elif '步骤' in format_lower or '流程' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['步骤']
        elif '列表' in format_lower or '项目符号' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['列表']
        elif 'markdown' in format_lower or 'md' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['markdown']
        elif '键值对' in format_lower or '字典' in format_lower:
            return self.OUTPUT_FORMAT_EXAMPLES['键值对']
        
        return ""
    
    def _generate_additional_notes(
        self, 
        scope_issue: Optional[Dict[str, Any]], 
        clarity_issue: Optional[Dict[str, Any]]
    ) -> str:
        notes = []
        
        if scope_issue and scope_issue.get('issues'):
            scope_notes = [
                "【任务范围优化建议】：",
                "- 避免使用过于宽泛的词汇（如：所有、全部、全面、完整等）",
                "- 使用范围限定词（如：仅、只、主要、重点等）",
                "- 明确列出所有需要处理的项，避免使用'等'、'等等'",
                "- 如果任务过大，建议分解为多个具体的子任务"
            ]
            notes.extend(scope_notes)
        
        if clarity_issue and clarity_issue.get('issues'):
            clarity_notes = [
                "\n【表述清晰度优化建议】：",
                "- 避免使用模糊词汇（如：适当、合适、合理、相关等）",
                "- 减少代词的使用（如：它、这个、那个等），明确指代对象",
                "- 避免使用多重否定，使用肯定表述",
                "- 定义可能有多种解释的术语"
            ]
            notes.extend(clarity_notes)
        
        if notes:
            return "## 优化补充说明\n" + "\n".join(notes)
        
        return ""
    
    def _count_sentences(self, text: str) -> int:
        if not text:
            return 0
        sentences = re.split(r'[。！？.!?]+', text)
        return len([s for s in sentences if s.strip()])
    
    def enhance_with_specific_examples(
        self, 
        prompt_input: PromptInput, 
        issues: List[Dict[str, Any]]
    ) -> str:
        basic_rewrite = self.rewrite(prompt_input, issues)
        
        enhancements = []
        
        task_goal = prompt_input.task_goal or ''
        if '翻译' in task_goal:
            enhancements.append('''
【翻译任务额外建议】：
- 明确目标语言和源语言
- 指定专业领域（如：技术文档、商务文档、文学作品等）
- 说明是否需要保留特定格式
- 提供专业术语对照表（如有）''')
        
        if '代码' in task_goal or '编程' in task_goal or '开发' in task_goal:
            enhancements.append('''
【代码任务额外建议】：
- 指定编程语言和版本
- 说明代码规范和风格要求
- 提供依赖库和版本信息
- 说明错误处理和日志要求''')
        
        if '分析' in task_goal or '数据' in task_goal:
            enhancements.append('''
【数据分析任务额外建议】：
- 明确分析维度和指标
- 指定输出图表类型（如适用）
- 说明数据来源和可信度
- 提供分析方法和模型要求''')
        
        if enhancements:
            return basic_rewrite + "\n\n" + "\n".join(enhancements)
        
        return basic_rewrite
