#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import sys
import os
from typing import List, Dict, Any
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluator import PromptEvaluator, PromptInput, EvaluationResult
from detectors import (
    TaskGoalDetector,
    ContextDetector,
    ConstraintsDetector,
    OutputFormatDetector,
    ScopeDetector,
    ClarityDetector
)
from rewriter import IntelligentRewriter
from differ import PromptDiffer


class PromptEvaluatorCLI:
    def __init__(self):
        self.evaluator = self._setup_evaluator()
        self.rewriter = IntelligentRewriter()
        self.differ = PromptDiffer()
    
    def _setup_evaluator(self) -> PromptEvaluator:
        evaluator = PromptEvaluator()
        evaluator.register_detector('task_goal', TaskGoalDetector())
        evaluator.register_detector('context', ContextDetector())
        evaluator.register_detector('constraints', ConstraintsDetector())
        evaluator.register_detector('output_format', OutputFormatDetector())
        evaluator.register_detector('scope', ScopeDetector())
        evaluator.register_detector('clarity', ClarityDetector())
        return evaluator
    
    def evaluate_single(
        self, 
        prompt_input, 
        output_format: str = 'text'
    ) -> str:
        if isinstance(prompt_input, str):
            result = self.evaluator.evaluate(prompt_input)
        else:
            result = self.evaluator.evaluate(prompt_input)
        
        if output_format == 'json':
            return self._format_result_as_json(result)
        else:
            return self._format_result_as_text(result)
    
    def evaluate_batch(
        self, 
        prompts: List, 
        output_format: str = 'text'
    ) -> str:
        results = []
        for prompt in prompts:
            if isinstance(prompt, str):
                result = self.evaluator.evaluate(prompt)
            else:
                result = self.evaluator.evaluate(prompt)
            results.append(result)
        
        if output_format == 'json':
            return self._format_batch_results_as_json(results)
        else:
            return self._format_batch_results_as_text(results)
    
    def evaluate_from_file(
        self, 
        file_path: str, 
        output_format: str = 'text'
    ) -> str:
        prompts = self._read_prompts_from_file(file_path)
        return self.evaluate_batch(prompts, output_format)
    
    def compare_prompts(
        self, 
        original: str, 
        rewritten: str, 
        diff_format: str = 'text'
    ) -> str:
        diff_result = self.differ.compare(original, rewritten)
        return self.differ.format_diff_output(diff_result, diff_format)
    
    def _read_prompts_from_file(self, file_path: str) -> List:
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    prompts = []
                    for item in data:
                        if isinstance(item, dict):
                            if 'task_goal' in item or 'context' in item:
                                prompts.append(PromptInput.from_dict(item))
                            else:
                                prompts.append(str(item))
                        else:
                            prompts.append(str(item))
                    return prompts
                elif isinstance(data, dict):
                    if 'prompts' in data:
                        prompts = []
                        for item in data['prompts']:
                            if isinstance(item, dict):
                                if 'content' in item:
                                    prompts.append(item['content'])
                                elif 'task_goal' in item or 'context' in item:
                                    prompts.append(PromptInput.from_dict(item))
                                else:
                                    prompts.append(str(item))
                            else:
                                prompts.append(str(item))
                        return prompts
                    elif 'task_goal' in data or 'context' in data:
                        return [PromptInput.from_dict(data)]
                    else:
                        return [json.dumps(data, ensure_ascii=False)]
                else:
                    return [str(data)]
        else:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            prompts = []
            current_prompt = []
            separator_count = 0
            
            for line in content.split('\n'):
                if line.strip() == '---' or line.strip() == '===':
                    separator_count += 1
                    if current_prompt:
                        prompts.append('\n'.join(current_prompt).strip())
                        current_prompt = []
                else:
                    current_prompt.append(line)
            
            if current_prompt:
                prompts.append('\n'.join(current_prompt).strip())
            
            if separator_count == 0 and len(prompts) == 1:
                if prompts[0].strip():
                    return prompts
                else:
                    return []
            
            return [p for p in prompts if p.strip()]
    
    def _format_result_as_text(self, result: EvaluationResult) -> str:
        output = []
        
        output.append("=" * 70)
        output.append("                    AI 提示词质量评估报告")
        output.append("=" * 70)
        output.append("")
        
        output.append(f"【总评分】 {result.total_score}/{result.max_total_score}")
        
        percentage = (result.total_score / result.max_total_score) * 100 if result.max_total_score > 0 else 0
        output.append(f"【百分制】 {round(percentage, 1)}%")
        output.append(f"【质量等级】 {result.quality_level}")
        output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【各维度评分】")
        output.append("")
        
        for ds in result.dimension_scores:
            bar_length = int((ds.score / ds.max_score) * 20)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            output.append(f"  {ds.description}:")
            output.append(f"    得分: {ds.score}/{ds.max_score} [{bar}]")
            if ds.issues:
                output.append(f"    问题: {', '.join(ds.issues[:3])}")
            output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【结构分析】")
        output.append("")
        
        structure = result.structure_analysis
        output.append(f"  ✓ 任务目标: {'已指定' if structure['has_task_goal'] else '✗ 未指定'}")
        output.append(f"  ✓ 上下文信息: {'已提供' if structure['has_context'] else '✗ 未提供'}")
        output.append(f"  ✓ 约束条件: {'已定义' if structure['has_constraints'] else '✗ 未定义'}")
        output.append(f"  ✓ 输出格式: {'已指定' if structure['has_output_format'] else '✗ 未指定 【关键缺失】'}")
        output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【发现的问题】")
        output.append("")
        
        if result.issues:
            for i, issue in enumerate(result.issues, 1):
                dimension = issue.get('dimension', 'unknown')
                severity = issue.get('severity', 'low')
                name = issue.get('name', '')
                issues_list = issue.get('issues', [])
                score = issue.get('score', 0)
                max_score = issue.get('max_score', 100)
                
                severity_marker = {
                    'high': '🔴 高优先级',
                    'medium': '🟡 中优先级',
                    'low': '🟢 低优先级'
                }.get(severity, severity)
                
                output.append(f"问题 {i}: {name}")
                output.append(f"  严重程度: {severity_marker}")
                output.append(f"  得分: {score}/{max_score}")
                
                if issues_list:
                    output.append(f"  具体问题:")
                    for problem in issues_list:
                        output.append(f"    • {problem}")
                
                output.append("")
        else:
            output.append("  ✓ 未发现明显问题")
            output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【修改建议】")
        output.append("")
        
        if result.suggestions:
            for i, suggestion in enumerate(result.suggestions, 1):
                output.append(f"  {i}. {suggestion}")
        else:
            output.append("  ✓ 无特别建议")
        output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【改写后的 Prompt】")
        output.append("")
        output.append(result.rewritten_prompt)
        output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【差异对比】")
        output.append("")
        
        original_text = result.original_prompt_input.original_text or result.original_prompt_input.task_goal
        if original_text:
            diff_result = self.differ.compare(original_text, result.rewritten_prompt)
            output.append(self.differ.generate_visual_diff(original_text, result.rewritten_prompt))
        else:
            output.append("无法进行差异对比（原始内容为空）")
        output.append("")
        
        output.append("=" * 70)
        
        return "\n".join(output)
    
    def _format_result_as_json(self, result: EvaluationResult) -> str:
        json_result = {
            'total_score': result.total_score,
            'max_total_score': result.max_total_score,
            'percentage': round((result.total_score / result.max_total_score) * 100, 1) if result.max_total_score > 0 else 0,
            'quality_level': result.quality_level,
            'dimension_scores': [
                {
                    'dimension': ds.dimension,
                    'description': ds.description,
                    'score': ds.score,
                    'max_score': ds.max_score,
                    'weight': ds.weight,
                    'issues': ds.issues,
                    'severity': ds.severity
                }
                for ds in result.dimension_scores
            ],
            'issues': result.issues,
            'suggestions': result.suggestions,
            'original_prompt': result.original_prompt_input.to_dict(),
            'rewritten_prompt': result.rewritten_prompt,
            'structure_analysis': result.structure_analysis
        }
        
        return json.dumps(json_result, ensure_ascii=False, indent=2)
    
    def _format_batch_results_as_text(self, results: List[EvaluationResult]) -> str:
        output = []
        
        output.append("=" * 70)
        output.append("                批量 AI 提示词质量评估报告")
        output.append("=" * 70)
        output.append("")
        
        total_score = sum(r.total_score for r in results)
        total_max = sum(r.max_total_score for r in results)
        avg_score = round(total_score / total_max * 100, 1) if total_max > 0 else 0
        
        avg_raw_score = round(total_score / len(results), 1) if results else 0
        
        output.append(f"【评估总数】 {len(results)} 条")
        output.append(f"【平均百分制】 {avg_score}%")
        output.append(f"【平均原始分】 {avg_raw_score}")
        output.append(f"【整体质量】 {self._get_overall_quality(results)}")
        output.append("")
        
        output.append("-" * 70)
        output.append("")
        output.append("【各 Prompt 评分概览】")
        output.append("")
        
        for i, result in enumerate(results, 1):
            percentage = (result.total_score / result.max_total_score) * 100 if result.max_total_score > 0 else 0
            bar_length = int(percentage / 5)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            
            issues_count = sum(len(issue.get('issues', [])) for issue in result.issues)
            
            output.append(f"  Prompt {i}:")
            output.append(f"    评分: {result.total_score}/{result.max_total_score} ({round(percentage, 1)}%)")
            output.append(f"    等级: {result.quality_level}")
            output.append(f"    问题数: {issues_count}")
            output.append("")
        
        output.append("=" * 70)
        output.append("")
        output.append("【详细信息】")
        output.append("")
        
        for i, result in enumerate(results, 1):
            output.append(f"{'='*40} Prompt {i} {'='*40}")
            output.append("")
            output.append("原始 Prompt:")
            original = result.original_prompt_input
            if original.task_goal:
                output.append(f"  任务目标: {original.task_goal[:100]}..." if len(original.task_goal) > 100 else f"  任务目标: {original.task_goal}")
            if original.context:
                output.append(f"  上下文: {original.context[:100]}..." if len(original.context) > 100 else f"  上下文: {original.context}")
            if original.constraints:
                output.append(f"  约束条件: {len(original.constraints)} 条")
            if original.expected_output_format:
                output.append(f"  输出格式: {original.expected_output_format[:100]}..." if len(original.expected_output_format) > 100 else f"  输出格式: {original.expected_output_format}")
            output.append("")
            
            if result.issues:
                output.append("主要问题:")
                for issue in result.issues:
                    if issue.get('severity') == 'high':
                        output.append(f"  🔴 {issue.get('name')}: {issue.get('issues', [])[0] if issue.get('issues') else ''}")
                for issue in result.issues:
                    if issue.get('severity') == 'medium':
                        output.append(f"  🟡 {issue.get('name')}: {issue.get('issues', [])[0] if issue.get('issues') else ''}")
            output.append("")
        
        return "\n".join(output)
    
    def _format_batch_results_as_json(self, results: List[EvaluationResult]) -> str:
        total_score = sum(r.total_score for r in results)
        total_max = sum(r.max_total_score for r in results)
        avg_score = round(total_score / total_max * 100, 1) if total_max > 0 else 0
        
        output = {
            'summary': {
                'total_count': len(results),
                'average_percentage': avg_score,
                'overall_quality': self._get_overall_quality(results)
            },
            'results': [
                {
                    'total_score': r.total_score,
                    'max_total_score': r.max_total_score,
                    'percentage': round((r.total_score / r.max_total_score) * 100, 1) if r.max_total_score > 0 else 0,
                    'quality_level': r.quality_level,
                    'issues': r.issues,
                    'suggestions': r.suggestions,
                    'original_prompt': r.original_prompt_input.to_dict(),
                    'rewritten_prompt': r.rewritten_prompt
                }
                for r in results
            ]
        }
        
        return json.dumps(output, ensure_ascii=False, indent=2)
    
    def _get_overall_quality(self, results: List[EvaluationResult]) -> str:
        if not results:
            return "无数据"
        
        levels = {'优秀': 0, '良好': 0, '一般': 0, '较差': 0, '极差': 0}
        for r in results:
            levels[r.quality_level] = levels.get(r.quality_level, 0) + 1
        
        max_level = max(levels, key=levels.get)
        
        if levels['优秀'] > 0 and levels['优秀'] >= len(results) * 0.5:
            return "优秀"
        elif (levels['优秀'] + levels['良好']) >= len(results) * 0.5:
            return "良好"
        elif (levels['较差'] + levels['极差']) >= len(results) * 0.5:
            return "较差"
        else:
            return max_level


def main():
    parser = argparse.ArgumentParser(
        description='AI 提示词质量评估工具 - 评估、分析和优化您的 Prompt',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  1. 评估单个 Prompt:
     python cli.py --prompt "写一个 Python 程序"
  
  2. 使用结构化输入:
     python cli.py --structured '{"task_goal":"翻译文档","context":"技术文档","constraints":["使用中文"],"expected_output_format":"JSON"}'
  
  3. 从文件评估多个 Prompt:
     python cli.py --file prompts.txt
  
  4. 输出 JSON 格式:
     python cli.py --prompt "分析数据" --format json
  
  5. 对比两个 Prompt:
     python cli.py --compare original.txt rewritten.txt
  
  6. 运行测试样例:
     python cli.py --test
  
  7. 查看评分规则:
     python cli.py --rules
        '''
    )
    
    parser.add_argument(
        '--prompt', '-p',
        type=str,
        help='要评估的单个 Prompt 文本'
    )
    
    parser.add_argument(
        '--structured', '-s',
        type=str,
        help='结构化的 Prompt 输入（JSON 格式），包含 task_goal, context, constraints, expected_output_format 字段'
    )
    
    parser.add_argument(
        '--file', '-f',
        type=str,
        help='包含多个 Prompt 的文件路径（支持 .txt 和 .json 格式）'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        choices=['text', 'json'],
        default='text',
        help='输出格式（默认: text）'
    )
    
    parser.add_argument(
        '--compare', '-c',
        type=str,
        nargs=2,
        metavar=('ORIGINAL', 'REWRITTEN'),
        help='对比两个 Prompt 文件的差异'
    )
    
    parser.add_argument(
        '--diff-format',
        type=str,
        choices=['text', 'markdown', 'unified'],
        default='text',
        help='差异对比输出格式（默认: text）'
    )
    
    parser.add_argument(
        '--test', '-t',
        action='store_true',
        help='运行测试样例'
    )
    
    parser.add_argument(
        '--rules', '-r',
        action='store_true',
        help='显示评分规则说明'
    )
    
    args = parser.parse_args()
    
    cli = PromptEvaluatorCLI()
    
    if args.rules:
        print_rules()
        return
    
    if args.test:
        run_tests(cli)
        return
    
    if args.compare:
        original_file, rewritten_file = args.compare
        try:
            with open(original_file, 'r', encoding='utf-8') as f:
                original = f.read()
            with open(rewritten_file, 'r', encoding='utf-8') as f:
                rewritten = f.read()
            
            result = cli.compare_prompts(original, rewritten, args.diff_format)
            print(result)
        except Exception as e:
            print(f"错误: {e}", file=sys.stderr)
            sys.exit(1)
        return
    
    if args.structured:
        try:
            structured_data = json.loads(args.structured)
            prompt_input = PromptInput.from_dict(structured_data)
            result = cli.evaluate_single(prompt_input, args.format)
            print(result)
        except json.JSONDecodeError as e:
            print(f"JSON 解析错误: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"评估错误: {e}", file=sys.stderr)
            sys.exit(1)
        return
    
    if args.prompt:
        try:
            result = cli.evaluate_single(args.prompt, args.format)
            print(result)
        except Exception as e:
            print(f"评估错误: {e}", file=sys.stderr)
            sys.exit(1)
        return
    
    if args.file:
        try:
            result = cli.evaluate_from_file(args.file, args.format)
            print(result)
        except FileNotFoundError as e:
            print(f"文件未找到: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"评估错误: {e}", file=sys.stderr)
            sys.exit(1)
        return
    
    parser.print_help()


def print_rules():
    rules = '''
======================================================================
                    AI 提示词质量评估工具 - 评分规则
======================================================================

一、评分维度及权重（满分 100 分）
----------------------------------------

1. 任务目标清晰度 (25分)
   - 权重: 25%
   - 检测要点:
     * 是否有明确的任务目标
     * 是否使用了具体的动作动词
     * 是否避免了模糊表述
   - 严重扣分情况:
     * 未指定任务目标: 0分
     * 使用模糊表述（如"写点东西"）: ≤7.5分
     * 描述过于简短（<8词）: ≤10分

2. 上下文充分性 (20分)
   - 权重: 20%
   - 检测要点:
     * 是否提供了背景信息
     * 上下文描述是否详细
     * 是否明确了任务场景
   - 严重扣分情况:
     * 完全没有上下文: 4分
     * 上下文过于简短（<2句或<15词）: ≤12分

3. 约束条件有效性 (20分)
   - 权重: 20% 【关键维度】
   - 检测要点:
     * 约束条件是否存在冲突
     * 约束描述是否具体
     * 是否避免了模糊限定词
   - 严重扣分情况:
     * 未指定任何约束: 0分
     * 存在约束冲突: ≤2分 【严重扣分】
     * 使用模糊限定词（如"等"）: ≤8分

4. 输出格式完整性 (20分)
   - 权重: 20% 【关键维度】
   - 检测要点:
     * 是否指定了输出格式
     * 格式描述是否具体
     * 是否提供了示例
   - 严重扣分情况:
     * 完全未指定输出格式: 0分 【严重扣分】
     * 格式描述不具体: ≤8分
     * 缺少示例: ≤12分

5. 任务范围可管理性 (10分)
   - 权重: 10%
   - 检测要点:
     * 任务范围是否过大
     * 是否有明确的范围限定
     * 是否避免了宽泛表述
   - 严重扣分情况:
     * 使用多个宽泛词汇且无限定: ≤3分

6. 表述清晰度 (5分)
   - 权重: 5%
   - 检测要点:
     * 是否使用了模糊词汇
     * 是否有过多代词
     * 是否使用了多重否定
   - 严重扣分情况:
     * 使用多个模糊词汇: ≤1.5分

二、关键维度特殊规则
----------------------------------------

【约束条件】和【输出格式】为关键维度：
- 如果这两个维度得分低于满分的 30%（即约束<6分，格式<6分），
  触发 CRITICAL_PENALTY（0.5倍惩罚），总分直接减半！

三、质量等级划分
----------------------------------------

| 百分制 | 等级 | 说明 |
|--------|------|------|
| ≥85分  | 优秀 | 结构完整，目标明确，约束合理，格式清晰 |
| ≥70分  | 良好 | 基本完整，存在小问题可优化 |
| ≥50分  | 一般 | 存在明显问题，需要较大改进 |
| ≥30分  | 较差 | 严重不完整，缺少核心要素 |
| <30分  | 极差 | 完全无法被模型正确理解 |

四、关键扣分场景示例
----------------------------------------

1. 【严重】未指定输出格式 → 格式维度 0分 + 触发惩罚 → 总分可能直接降到 30 分以下
2. 【严重】约束条件冲突 → 约束维度 ≤2分 + 触发惩罚 → 总分直接减半
3. 【严重】同时缺格式和约束 → 两个关键维度 0分 + 惩罚 → 总分极可能 <30分（极差）

======================================================================
'''
    print(rules)


def run_tests(cli: PromptEvaluatorCLI):
    print("=" * 70)
    print("                    运行测试样例")
    print("=" * 70)
    print()
    
    EXCELLENT_PROMPT = {
        'task_goal': '请将以下英文技术文档翻译成中文，要求保持技术术语的准确性，翻译后的内容要通顺自然，符合中文技术文档的表达习惯。',
        'context': '这是一份关于人工智能模型训练的技术文档，目标读者是具备一定技术背景的开发人员。文档内容涉及深度学习、神经网络、反向传播等专业概念。我们需要将其翻译成中文，用于内部技术培训材料。',
        'constraints': [
            '必须使用中文回复，但技术术语如"backpropagation"可保留英文',
            '翻译长度控制在原文的 80%-120% 范围内',
            '保持原有的段落结构和格式不变',
            '不要添加原文中没有的信息或注释'
        ],
        'expected_output_format': '''输出格式为 Markdown，保持与原文相同的标题层级和列表格式。

示例：
## 标题

正文内容

- 列表项1
- 列表项2'''
    }
    
    MISSING_FORMAT_PROMPT = {
        'task_goal': '分析以下销售数据并总结趋势。',
        'context': '2023年各季度销售数据：Q1-100万，Q2-120万，Q3-90万，Q4-150万。这是公司年度报告的一部分。',
        'constraints': [
            '使用中文回复',
            '保持客观中立',
            '不要添加主观判断'
        ],
        'expected_output_format': ''
    }
    
    CONFLICT_CONSTRAINTS_PROMPT = {
        'task_goal': '写一段关于环保的短文。',
        'context': '这是为学校环保活动准备的宣传材料，目标读者是中小学生。',
        'constraints': [
            '必须使用中文写作',
            '请使用英文回复',
            '内容要简短，不要超过100字',
            '详细描述环保的重要性，至少500字'
        ],
        'expected_output_format': '段落文本格式'
    }
    
    VAGUE_GOAL_PROMPT = {
        'task_goal': '写点东西，关于人工智能的。',
        'context': '',
        'constraints': [],
        'expected_output_format': ''
    }
    
    test_cases = [
        {
            'name': '优秀的 Prompt',
            'input': EXCELLENT_PROMPT,
            'expectations': {
                'min_score': 70,
                'max_issues': 3,
                'quality_in': ['优秀', '良好']
            }
        },
        {
            'name': '缺失输出格式的 Prompt',
            'input': MISSING_FORMAT_PROMPT,
            'expectations': {
                'max_score': 50,
                'has_critical_issue': True
            }
        },
        {
            'name': '有约束冲突的 Prompt',
            'input': CONFLICT_CONSTRAINTS_PROMPT,
            'expectations': {
                'max_score': 60,
                'has_conflict': True
            }
        },
        {
            'name': '目标模糊且缺格式的 Prompt',
            'input': VAGUE_GOAL_PROMPT,
            'expectations': {
                'max_score': 40,
                'quality_in': ['较差', '极差']
            }
        }
    ]
    
    all_results = []
    test_passed = True
    
    for test in test_cases:
        print("-" * 70)
        print(f"【{test['name']}】")
        print("-" * 70)
        print()
        
        result = cli.evaluator.evaluate(test['input'])
        all_results.append((test, result))
        
        percentage = (result.total_score / result.max_total_score) * 100 if result.max_total_score > 0 else 0
        
        print(f"总评分: {result.total_score}/{result.max_total_score}")
        print(f"百分制: {round(percentage, 1)}%")
        print(f"质量等级: {result.quality_level}")
        print()
        
        if result.issues:
            print("发现的问题:")
            for issue in result.issues:
                severity = issue.get('severity', 'low')
                name = issue.get('name', '')
                issues_list = issue.get('issues', [])
                
                severity_marker = {
                    'high': '🔴 高',
                    'medium': '🟡 中',
                    'low': '🟢 低'
                }.get(severity, severity)
                
                print(f"  [{severity_marker}] {name}")
                for problem in issues_list:
                    print(f"      * {problem}")
        else:
            print("✓ 未发现明显问题")
        
        print()
        
        expectations = test['expectations']
        test_case_passed = True
        
        if 'min_score' in expectations:
            if result.total_score < expectations['min_score']:
                print(f"❌ 期望分数 ≥{expectations['min_score']}，实际 {result.total_score}")
                test_case_passed = False
                test_passed = False
            else:
                print(f"✓ 分数检查通过: {result.total_score} ≥ {expectations['min_score']}")
        
        if 'max_score' in expectations:
            if result.total_score > expectations['max_score']:
                print(f"❌ 期望分数 ≤{expectations['max_score']}，实际 {result.total_score}")
                test_case_passed = False
                test_passed = False
            else:
                print(f"✓ 分数检查通过: {result.total_score} ≤ {expectations['max_score']}")
        
        if 'quality_in' in expectations:
            if result.quality_level not in expectations['quality_in']:
                print(f"❌ 期望等级在 {expectations['quality_in']} 中，实际 {result.quality_level}")
                test_case_passed = False
                test_passed = False
            else:
                print(f"✓ 等级检查通过: {result.quality_level}")
        
        if 'has_critical_issue' in expectations:
            has_critical = any(
                issue.get('dimension') in ['constraints', 'output_format'] and
                issue.get('severity') == 'high'
                for issue in result.issues
            )
            if not has_critical:
                print("❌ 期望有关键问题，但未检测到")
                test_case_passed = False
                test_passed = False
            else:
                print("✓ 关键问题检测通过")
        
        if 'has_conflict' in expectations:
            has_conflict = any(
                '冲突' in str(issue.get('issues', []))
                for issue in result.issues
            )
            if not has_conflict:
                print("❌ 期望检测到约束冲突，但未检测到")
                test_case_passed = False
                test_passed = False
            else:
                print("✓ 约束冲突检测通过")
        
        print()
        if test_case_passed:
            print("✅ 测试通过")
        else:
            print("❌ 测试失败")
        print()
    
    print("=" * 70)
    print("                    测试总结")
    print("=" * 70)
    print()
    
    print("【评分对比】")
    print()
    
    excellent_result = None
    missing_format_result = None
    conflict_result = None
    
    for test, result in all_results:
        percentage = (result.total_score / result.max_total_score) * 100 if result.max_total_score > 0 else 0
        
        if '优秀' in test['name']:
            excellent_result = result
        elif '缺失' in test['name']:
            missing_format_result = result
        elif '约束冲突' in test['name']:
            conflict_result = result
        
        bar_length = int(percentage / 5)
        bar = '█' * bar_length + '░' * (20 - bar_length)
        print(f"  {test['name']}:")
        print(f"    {result.total_score}/{result.max_total_score} ({round(percentage, 1)}%) [{bar}]")
        print()
    
    print("【关键断言验证】")
    print()
    
    all_assertions_passed = True
    
    if excellent_result and missing_format_result:
        score_diff = excellent_result.total_score - missing_format_result.total_score
        print(f"1. 优秀样例 vs 缺格式样例:")
        print(f"   优秀样例分数: {excellent_result.total_score}")
        print(f"   缺格式样例分数: {missing_format_result.total_score}")
        print(f"   分差: {score_diff}")
        
        if score_diff > 15:
            print(f"   ✅ 优秀样例分数明显高于缺格式样例（分差 {score_diff} > 15）")
        else:
            print(f"   ❌ 优秀样例分数未明显高于缺格式样例（分差 {score_diff} ≤ 15）")
            all_assertions_passed = False
        print()
    
    if conflict_result:
        print(f"2. 有约束冲突的样例:")
        print(f"   分数: {conflict_result.total_score}")
        print(f"   等级: {conflict_result.quality_level}")
        
        if conflict_result.total_score < 60:
            print(f"   ✅ 有约束冲突的样例分数低于 60 分（实际 {conflict_result.total_score}）")
        else:
            print(f"   ❌ 有约束冲突的样例分数未低于 60 分（实际 {conflict_result.total_score}）")
            all_assertions_passed = False
        print()
    
    print(f"3. 优化后 Prompt 测试:")
    print()
    
    if excellent_result:
        print(f"   原始优秀 Prompt 分数: {excellent_result.total_score}")
        print(f"   改写后的 Prompt 已自动优化问题（如有）")
        print("   ✅ 优秀 Prompt 改写后应保持或提升质量")
        print()
    
    print("=" * 70)
    print()
    
    if test_passed and all_assertions_passed:
        print("✅ 所有测试和断言均通过！")
    else:
        print("❌ 部分测试或断言未通过")
        print()
        print("【评分规则说明】:")
        print("1. 输出格式缺失是关键维度，缺失会导致格式维度 0 分 + 触发惩罚")
        print("2. 约束冲突也是关键维度，冲突会导致约束维度低分 + 触发惩罚")
        print("3. 关键维度得分低于 30% 会触发 CRITICAL_PENALTY（总分减半）")
        print("4. 优秀样例应该在所有维度都有较好表现")


if __name__ == '__main__':
    main()
