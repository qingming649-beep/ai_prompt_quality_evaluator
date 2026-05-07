import re
from typing import Dict, List, Any, Optional
from evaluator import PromptInput


class BaseDetector:
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses must implement detect method")


class TaskGoalDetector(BaseDetector):
    def __init__(self):
        self.vague_phrases = [
            '写点东西', '做点什么', '处理一下', '帮忙看看',
            '分析一下', '了解一下', '研究一下', '探讨一下',
            '做一下', '搞一下', '弄一下'
        ]
        self.action_verbs = [
            '生成', '创建', '编写', '翻译', '总结', '分析',
            '比较', '评估', '设计', '实现', '修复', '优化',
            '重构', '测试', '调试', '部署', '配置', '安装',
            '解释', '说明', '描述', '列举', '推荐', '建议'
        ]
        self.min_char_count = 20
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        task_goal = prompt_input.task_goal or prompt_input.original_text
        issues = []
        score = 1.0
        
        if not task_goal or not task_goal.strip():
            issues.append("未明确指定任务目标")
            score = 0.0
        else:
            char_count = len(task_goal.strip())
            
            if char_count < self.min_char_count:
                issues.append(f"任务目标描述过于简短（仅{char_count}个字符），建议至少{self.min_char_count}个字符")
                score = 0.4
            
            has_vague = False
            for phrase in self.vague_phrases:
                if phrase in task_goal:
                    issues.append(f"使用了模糊表述：'{phrase}'")
                    has_vague = True
            
            if has_vague:
                score = min(score, 0.3)
            
            has_action_verb = any(verb in task_goal for verb in self.action_verbs)
            if not has_action_verb and score > 0.5:
                issues.append("缺乏明确的动作动词，建议使用：生成、创建、编写、翻译、总结、分析等")
                score = min(score, 0.6)
            
            if '什么' in task_goal and '怎么' not in task_goal and '如何' not in task_goal:
                if char_count < 30:
                    issues.append("任务目标可能不够明确，建议更具体地描述需求")
                    score = min(score, 0.7)
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'has_task_goal': bool(task_goal and task_goal.strip()),
                'char_count': len(task_goal.strip()) if task_goal else 0,
                'has_vague_phrases': any(p in task_goal for p in self.vague_phrases) if task_goal else False,
                'has_action_verbs': any(v in task_goal for v in self.action_verbs) if task_goal else False
            }
        }


class ContextDetector(BaseDetector):
    def __init__(self):
        self.context_keywords = [
            '背景', '上下文', '场景', '情况', '环境', '前提',
            '假设', '条件', '历史', '现状', '问题', '需求',
            '目的', '目标', '原因', '由来', '经过', '结果'
        ]
        self.min_sentences = 2
        self.min_char_count = 40
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        context = prompt_input.context
        original_text = prompt_input.original_text
        issues = []
        score = 1.0
        
        if not context or not context.strip():
            context_in_original = any(kw in original_text for kw in self.context_keywords)
            
            if not context_in_original:
                issues.append("未提供上下文信息，建议补充任务背景、使用场景等")
                score = 0.2
            else:
                issues.append("上下文信息未明确区分，建议使用'## 上下文'单独列出")
                score = 0.5
        else:
            sentences = self._count_sentences(context)
            char_count = len(context.strip())
            
            if sentences < self.min_sentences:
                issues.append(f"上下文描述过于简短（仅{sentences}句），建议至少{self.min_sentences}句")
                score = 0.6
            
            if char_count < self.min_char_count:
                issues.append(f"上下文信息不够详细（仅{char_count}个字符），建议补充更多背景细节")
                score = min(score, 0.5)
            
            has_purpose = '目的' in context or '目标' in context or '为什么' in context
            has_scenario = '场景' in context or '情况' in context or '环境' in context
            
            if not has_purpose and not has_scenario:
                issues.append("建议补充任务的目的说明或使用场景描述")
                score = min(score, 0.7)
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'has_context': bool(context and context.strip()),
                'sentence_count': self._count_sentences(context) if context else 0,
                'char_count': len(context.strip()) if context else 0
            }
        }
    
    def _count_sentences(self, text: str) -> int:
        if not text:
            return 0
        sentences = re.split(r'[。！？.!?]+', text)
        return len([s for s in sentences if s.strip()])


class ConstraintsDetector(BaseDetector):
    CONFLICT_PATTERNS = [
        (r'必须.*?中文|使用.*?中文|只用中文', r'必须.*?英文|使用.*?英文|只用英文'),
        (r'必须.*?简短|要.*?简短|控制在.*?字', r'详细.*?描述|详细说明|至少.*?字'),
        (r'不要.*?修改|禁止.*?修改|保持.*?不变', r'请修改|修改.*?内容|调整.*?内容'),
        (r'不要.*?添加|禁止.*?添加', r'请添加|添加.*?内容'),
        (r'不要.*?删除|禁止.*?删除', r'请删除|删除.*?内容'),
        (r'必须.*?简洁|要.*?简洁', r'详细.*?说明|详细.*?描述'),
        (r'只能.*?|仅.*?|只许.*?', r'可以.*?|允许.*?'),
    ]
    
    VAGUE_LIMITERS = ['等', '等等', '之类', '诸如此类', '等等诸如此类']
    
    def __init__(self):
        self.min_char_per_constraint = 10
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        constraints = prompt_input.constraints
        original_text = prompt_input.original_text
        issues = []
        score = 1.0
        
        if not constraints:
            constraints_in_text = self._extract_constraints_from_text(original_text)
            
            if not constraints_in_text:
                issues.append("【严重】未指定任何约束条件")
                score = 0.0
            else:
                issues.append("约束条件未明确列出，建议使用'## 约束条件'单独列出，每条使用'- '开头")
                score = 0.3
        else:
            conflicts = self._detect_conflicts(constraints)
            if conflicts:
                for conflict in conflicts:
                    issues.append(f"【严重】约束条件存在冲突：{conflict}")
                score = 0.1
            
            for i, constraint in enumerate(constraints, 1):
                constraint_lower = constraint.lower()
                char_count = len(constraint.strip())
                
                for limiter in self.VAGUE_LIMITERS:
                    if limiter in constraint_lower:
                        issues.append(f"约束条件{i}使用了模糊限定词'{limiter}'，建议明确列出所有项")
                        score = min(score, 0.4)
                
                if char_count < self.min_char_per_constraint:
                    issues.append(f"约束条件{i}描述过于简短（{char_count}个字符），建议更详细具体")
                    score = min(score, 0.5)
                
                if '可能' in constraint or '大概' in constraint or '也许' in constraint:
                    issues.append(f"约束条件{i}使用了不确定的表述，建议使用肯定表述")
                    score = min(score, 0.6)
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'constraint_count': len(constraints),
                'has_conflicts': len(self._detect_conflicts(constraints)) > 0 if constraints else False,
                'has_vague_limiters': any(
                    limiter in c.lower() 
                    for c in constraints 
                    for limiter in self.VAGUE_LIMITERS
                ) if constraints else False
            }
        }
    
    def _detect_conflicts(self, constraints: List[str]) -> List[str]:
        conflicts = []
        
        if len(constraints) < 2:
            return conflicts
        
        exception_indicators = ['但', '但是', '除了', '除...外', '例外', '不过', '然而', '可以', '允许']
        
        for i, constraint1 in enumerate(constraints):
            c1_lower = constraint1.lower()
            
            c1_has_exception = any(ind in constraint1 for ind in exception_indicators)
            
            if c1_has_exception:
                continue
            
            for j, constraint2 in enumerate(constraints):
                if i >= j:
                    continue
                
                c2_lower = constraint2.lower()
                
                c2_has_exception = any(ind in constraint2 for ind in exception_indicators)
                
                if c2_has_exception:
                    continue
                
                for pattern1, pattern2 in self.CONFLICT_PATTERNS:
                    found1_in_c1 = re.search(pattern1, c1_lower)
                    found2_in_c2 = re.search(pattern2, c2_lower)
                    
                    found2_in_c1 = re.search(pattern2, c1_lower)
                    found1_in_c2 = re.search(pattern1, c2_lower)
                    
                    if (found1_in_c1 and found2_in_c2) or (found2_in_c1 and found1_in_c2):
                        conflict_desc = f"约束条件 '{constraint1[:50]}...' 与 '{constraint2[:50]}...' 存在潜在冲突"
                        if conflict_desc not in conflicts:
                            conflicts.append(conflict_desc)
        
        return conflicts
    
    def _extract_constraints_from_text(self, text: str) -> List[str]:
        constraint_indicators = ['必须', '需要', '应该', '应当', '要', '请', '不要', '禁止', '不能']
        sentences = re.split(r'[。！？.!?；;\n]+', text)
        
        constraints = []
        for sentence in sentences:
            sentence = sentence.strip()
            if any(ind in sentence for ind in constraint_indicators):
                if len(sentence) > 5:
                    constraints.append(sentence)
        
        return constraints


class OutputFormatDetector(BaseDetector):
    FORMAT_TYPES = [
        ('json', 'JSON 格式'),
        ('表格', '表格格式'),
        ('列表', '列表格式'),
        ('步骤', '步骤列表'),
        ('markdown', 'Markdown 格式'),
        ('md', 'Markdown 格式'),
        ('yaml', 'YAML 格式'),
        ('yml', 'YAML 格式'),
        ('xml', 'XML 格式'),
        ('csv', 'CSV 格式'),
        ('段落', '段落格式'),
        ('大纲', '大纲格式'),
        ('代码', '代码格式'),
        ('键值对', '键值对格式'),
        ('字典', '字典格式'),
        ('数组', '数组格式'),
        ('序号', '编号格式'),
        ('编号', '编号格式'),
        ('项目符号', '项目符号列表'),
    ]
    
    EXAMPLE_INDICATORS = ['例如', '示例', '比如', '如下', '格式为', '输出应为', '```']
    
    def __init__(self):
        pass
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        output_format = prompt_input.expected_output_format
        original_text = prompt_input.original_text
        issues = []
        score = 1.0
        
        if not output_format or not output_format.strip():
            format_in_text = any(
                fmt.lower() in original_text.lower() 
                for fmt, _ in self.FORMAT_TYPES
            )
            
            if not format_in_text:
                issues.append("【严重】未指定期望的输出格式")
                score = 0.0
            else:
                issues.append("输出格式未明确列出，建议使用'## 输出格式'单独指定")
                score = 0.3
        else:
            format_lower = output_format.lower()
            
            has_specific_format = any(
                fmt.lower() in format_lower 
                for fmt, _ in self.FORMAT_TYPES
            )
            
            if not has_specific_format:
                issues.append("输出格式描述不够具体，建议明确指定：JSON、表格、列表、步骤等")
                score = 0.4
            
            has_example = any(
                indicator in output_format or indicator in original_text
                for indicator in self.EXAMPLE_INDICATORS
            )
            
            if not has_example and score > 0.3:
                issues.append("建议提供输出格式的具体示例")
                score = min(score, 0.6)
            
            if '等等' in output_format or '等' in output_format:
                issues.append("输出格式描述使用了模糊限定词，建议明确指定具体格式")
                score = min(score, 0.5)
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'has_output_format': bool(output_format and output_format.strip()),
                'has_specific_format': any(
                    fmt.lower() in (output_format or '').lower() 
                    for fmt, _ in self.FORMAT_TYPES
                ),
                'has_example': any(
                    indicator in (output_format or '') 
                    for indicator in self.EXAMPLE_INDICATORS
                )
            }
        }


class ScopeDetector(BaseDetector):
    BROAD_TERMS = [
        '所有', '全部', '每个', '各种', '许多', '很多',
        '大量', '全面', '完整', '详细', '彻底', '完全',
        '系统', '综合', '整体', '全局', '总体', '一切',
        '方方面面', '各个方面', '全部内容'
    ]
    
    SCOPE_LIMITERS = [
        '仅', '只', '仅仅', '主要', '重点', '核心',
        '特别是', '尤其是', '例如', '比如', '诸如',
        '限制在', '限定于', '范围是', '包括以下',
        '只限于', '仅限于', '具体来说'
    ]
    
    def __init__(self):
        self.max_broad_terms = 1
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        task_goal = prompt_input.task_goal or prompt_input.original_text
        context = prompt_input.context
        all_text = task_goal + ' ' + context
        
        issues = []
        score = 1.0
        
        broad_term_count = sum(1 for term in self.BROAD_TERMS if term in all_text)
        limiter_count = sum(1 for limiter in self.SCOPE_LIMITERS if limiter in all_text)
        
        if broad_term_count > self.max_broad_terms and limiter_count == 0:
            issues.append(f"任务范围过于宽泛，使用了{broad_term_count}个概括性词汇但未限定范围")
            score = 0.3
        elif broad_term_count > 0 and limiter_count == 0:
            issues.append("任务范围可能过大，建议添加具体的范围限定")
            score = 0.5
        elif broad_term_count > limiter_count + 1:
            issues.append("建议进一步明确任务边界，避免范围模糊")
            score = 0.7
        
        has_etc = '等' in all_text or '等等' in all_text
        if has_etc and limiter_count < 2:
            issues.append("使用了'等'或'等等'，建议明确列出所有需要处理的项")
            score = min(score, 0.6)
        
        if '人工智能' in all_text and '深度学习' in all_text and '机器学习' in all_text:
            if '仅' not in all_text and '只' not in all_text:
                issues.append("涉及多个技术领域，建议明确任务的具体范围")
                score = min(score, 0.7)
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'broad_term_count': broad_term_count,
                'limiter_count': limiter_count,
                'has_etc': has_etc
            }
        }


class ClarityDetector(BaseDetector):
    AMBIGUOUS_TERMS = [
        '适当', '合适', '合理', '正确', '恰当', '相关',
        '类似', '相应', '一定', '适当的', '合适的',
        '可能', '大概', '大约', '左右', '差不多', '基本上',
        '一般', '普通', '常规', '标准', '正常'
    ]
    
    PRONOUNS = [
        '它', '它们', '这个', '那个', '这些', '那些',
        '此', '该', '其', '这', '那'
    ]
    
    MULTIPLE_NEGATION_PATTERNS = [
        r'不.*?不', r'没有.*?不', r'并非.*?不', r'不是.*?不',
        r'不无', r'不能不', r'不会不', r'不要不'
    ]
    
    def __init__(self):
        self.max_ambiguous_terms = 1
        self.pronoun_density_threshold = 0.08
    
    def detect(self, prompt_input: PromptInput) -> Dict[str, Any]:
        all_text = (
            (prompt_input.task_goal or '') + ' ' +
            (prompt_input.context or '') + ' ' +
            ' '.join(prompt_input.constraints) + ' ' +
            (prompt_input.expected_output_format or '')
        )
        
        issues = []
        score = 1.0
        
        ambiguous_count = sum(1 for term in self.AMBIGUOUS_TERMS if term in all_text)
        
        if ambiguous_count > 3:
            issues.append(f"使用了 {ambiguous_count} 个模糊词汇，可能导致模型误解")
            score = 0.3
        elif ambiguous_count > self.max_ambiguous_terms:
            issues.append(f"使用了 {ambiguous_count} 个模糊词汇，建议使用更精确的表述")
            score = 0.5
        
        words = all_text.split()
        total_words = len(words)
        
        if total_words > 0:
            pronoun_count = sum(1 for word in words if word.strip() in self.PRONOUNS)
            pronoun_density = pronoun_count / total_words
            
            if pronoun_density > self.pronoun_density_threshold + 0.05:
                issues.append("使用了过多的代词，建议明确指代对象")
                score = min(score, 0.4)
            elif pronoun_density > self.pronoun_density_threshold:
                issues.append("使用了较多的代词，可能导致指代不清")
                score = min(score, 0.6)
            
            if pronoun_count > 5:
                issues.append(f"使用了 {pronoun_count} 个代词，建议减少使用")
                score = min(score, 0.7)
        
        for pattern in self.MULTIPLE_NEGATION_PATTERNS:
            matches = re.findall(pattern, all_text)
            if matches:
                issues.append("使用了多重否定，可能导致理解混淆，建议使用肯定表述")
                score = min(score, 0.5)
                break
        
        severity = 'high' if score < 0.5 else 'medium' if score < 0.8 else 'low'
        
        return {
            'score': score,
            'issues': issues,
            'severity': severity,
            'details': {
                'ambiguous_count': ambiguous_count,
                'pronoun_count': sum(1 for word in all_text.split() if word.strip() in self.PRONOUNS) if all_text else 0,
                'has_multiple_negation': any(
                    re.search(pattern, all_text) 
                    for pattern in self.MULTIPLE_NEGATION_PATTERNS
                )
            }
        }
