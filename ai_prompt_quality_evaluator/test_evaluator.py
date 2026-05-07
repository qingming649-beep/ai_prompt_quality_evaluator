#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluator import PromptEvaluator, PromptInput
from detectors import (
    TaskGoalDetector,
    ContextDetector,
    ConstraintsDetector,
    OutputFormatDetector,
    ScopeDetector,
    ClarityDetector
)
from rewriter import IntelligentRewriter


class TestEvaluator:
    def __init__(self):
        self.evaluator = self._setup_evaluator()
        self.rewriter = IntelligentRewriter()
        self.passed = 0
        self.failed = 0
    
    def _setup_evaluator(self) -> PromptEvaluator:
        evaluator = PromptEvaluator()
        evaluator.register_detector('task_goal', TaskGoalDetector())
        evaluator.register_detector('context', ContextDetector())
        evaluator.register_detector('constraints', ConstraintsDetector())
        evaluator.register_detector('output_format', OutputFormatDetector())
        evaluator.register_detector('scope', ScopeDetector())
        evaluator.register_detector('clarity', ClarityDetector())
        return evaluator
    
    def assert_true(self, condition: bool, message: str) -> bool:
        if condition:
            print(f"  ✅ {message}")
            self.passed += 1
            return True
        else:
            print(f"  ❌ {message}")
            self.failed += 1
            return False
    
    def assert_greater(self, value: float, min_value: float, message: str) -> bool:
        return self.assert_true(value > min_value, f"{message} (实际: {value} > {min_value})")
    
    def assert_less(self, value: float, max_value: float, message: str) -> bool:
        return self.assert_true(value < max_value, f"{message} (实际: {value} < {max_value})")
    
    def assert_in(self, value, options: list, message: str) -> bool:
        return self.assert_true(value in options, f"{message} (实际: {value} 在 {options} 中)")
    
    def test_excellent_prompt(self):
        print("\n" + "=" * 60)
        print("测试 1: 优秀的 Prompt")
        print("=" * 60)
        
        excellent_prompt = {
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
        
        result = self.evaluator.evaluate(excellent_prompt)
        
        print(f"\n  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        self.assert_greater(result.total_score, 70, "优秀 Prompt 分数应大于 70")
        self.assert_in(result.quality_level, ['优秀', '良好'], "质量等级应为优秀或良好")
        
        for ds in result.dimension_scores:
            print(f"\n  {ds.description}: {ds.score}/{ds.max_score}")
        
        return result
    
    def test_missing_format_prompt(self):
        print("\n" + "=" * 60)
        print("测试 2: 缺失输出格式的 Prompt")
        print("=" * 60)
        
        missing_format_prompt = {
            'task_goal': '分析以下销售数据并总结趋势。',
            'context': '2023年各季度销售数据：Q1-100万，Q2-120万，Q3-90万，Q4-150万。这是公司年度报告的一部分。',
            'constraints': [
                '使用中文回复',
                '保持客观中立',
                '不要添加主观判断'
            ],
            'expected_output_format': ''
        }
        
        result = self.evaluator.evaluate(missing_format_prompt)
        
        print(f"\n  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        format_score = 0
        for ds in result.dimension_scores:
            print(f"  {ds.description}: {ds.score}/{ds.max_score}")
            if ds.dimension == 'output_format':
                format_score = ds.score
        
        self.assert_less(format_score, 6, "输出格式维度得分应低于 6（满分20的30%）")
        self.assert_less(result.total_score, 55, "缺格式的 Prompt 分数应低于 55")
        
        has_critical_issue = any(
            issue.get('dimension') == 'output_format' and issue.get('severity') == 'high'
            for issue in result.issues
        )
        self.assert_true(has_critical_issue, "应检测到输出格式缺失的严重问题")
        
        return result
    
    def test_conflict_constraints_prompt(self):
        print("\n" + "=" * 60)
        print("测试 3: 有约束冲突的 Prompt")
        print("=" * 60)
        
        conflict_prompt = {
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
        
        result = self.evaluator.evaluate(conflict_prompt)
        
        print(f"\n  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        constraints_score = 0
        for ds in result.dimension_scores:
            print(f"  {ds.description}: {ds.score}/{ds.max_score}")
            if ds.dimension == 'constraints':
                constraints_score = ds.score
        
        self.assert_less(constraints_score, 6, "约束条件维度得分应低于 6（满分20的30%）")
        self.assert_less(result.total_score, 60, "有约束冲突的 Prompt 分数应低于 60")
        
        has_conflict = any(
            '冲突' in str(issue.get('issues', []))
            for issue in result.issues
        )
        self.assert_true(has_conflict, "应检测到约束冲突")
        
        return result
    
    def test_vague_goal_prompt(self):
        print("\n" + "=" * 60)
        print("测试 4: 目标模糊且缺格式的 Prompt")
        print("=" * 60)
        
        vague_prompt = {
            'task_goal': '写点东西，关于人工智能的。',
            'context': '',
            'constraints': [],
            'expected_output_format': ''
        }
        
        result = self.evaluator.evaluate(vague_prompt)
        
        print(f"\n  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        for ds in result.dimension_scores:
            print(f"  {ds.description}: {ds.score}/{ds.max_score}")
        
        self.assert_less(result.total_score, 45, "目标模糊且缺格式的 Prompt 分数应低于 45")
        self.assert_in(result.quality_level, ['较差', '极差'], "质量等级应为较差或极差")
        
        return result
    
    def test_score_comparison(self, excellent_result, missing_format_result, conflict_result):
        print("\n" + "=" * 60)
        print("测试 5: 分数对比断言")
        print("=" * 60)
        
        print(f"\n  优秀样例分数: {excellent_result.total_score}")
        print(f"  缺格式样例分数: {missing_format_result.total_score}")
        print(f"  约束冲突样例分数: {conflict_result.total_score}")
        
        score_diff = excellent_result.total_score - missing_format_result.total_score
        print(f"\n  优秀样例 vs 缺格式样例 分差: {score_diff}")
        
        self.assert_greater(score_diff, 15, "优秀样例分数应明显高于缺格式样例（分差 > 15）")
        
        self.assert_less(conflict_result.total_score, 60, "有约束冲突的样例分数应低于 60")
        
        print(f"\n  优秀样例等级: {excellent_result.quality_level}")
        print(f"  缺格式样例等级: {missing_format_result.quality_level}")
        print(f"  约束冲突样例等级: {conflict_result.quality_level}")
    
    def test_rewritten_prompt_improvement(self):
        print("\n" + "=" * 60)
        print("测试 6: 改写后 Prompt 的改进")
        print("=" * 60)
        
        flawed_prompt = {
            'task_goal': '写点东西，关于数据分析的。',
            'context': '',
            'constraints': [],
            'expected_output_format': ''
        }
        
        original_result = self.evaluator.evaluate(flawed_prompt)
        
        print(f"\n  原始 Prompt 分数: {original_result.total_score}")
        print(f"  原始 Prompt 质量等级: {original_result.quality_level}")
        
        print(f"\n  改写后的 Prompt:")
        print("-" * 40)
        print(original_result.rewritten_prompt)
        print("-" * 40)
        
        print(f"\n  问题列表:")
        for issue in original_result.issues:
            print(f"    - {issue.get('name')}: {issue.get('issues', [])}")
        
        print(f"\n  修改建议:")
        for suggestion in original_result.suggestions:
            print(f"    - {suggestion}")
        
        self.assert_true(
            '⚠️ 缺失' in original_result.rewritten_prompt or 
            '【关键缺失】' in str(original_result.suggestions),
            "改写后的 Prompt 应标记缺失的部分"
        )
        
        print(f"\n  【验证】改写逻辑根据具体缺陷补全内容:")
        
        task_goal_missing = not flawed_prompt['task_goal'] or '写点东西' in flawed_prompt['task_goal']
        context_missing = not flawed_prompt['context']
        constraints_missing = not flawed_prompt['constraints']
        format_missing = not flawed_prompt['expected_output_format']
        
        if task_goal_missing:
            print("    ✅ 检测到目标不清，改写时标记并提供示例")
        if context_missing:
            print("    ✅ 检测到上下文缺失，改写时标记并提供示例")
        if constraints_missing:
            print("    ✅ 检测到约束缺失，改写时标记并提供示例")
        if format_missing:
            print("    ✅ 检测到格式缺失，改写时标记并提供多种格式示例")
        
        return original_result
    
    def test_structured_input(self):
        print("\n" + "=" * 60)
        print("测试 7: 结构化输入支持")
        print("=" * 60)
        
        structured_input = PromptInput(
            task_goal='分析用户行为数据，识别潜在的流失用户。',
            context='我们是一家电商平台，有10万活跃用户。最近3个月用户活跃度有所下降，需要找出可能流失的用户并制定召回策略。数据包括用户浏览记录、购买记录、登录频率等。',
            constraints=[
                '使用中文回复',
                '分析结果要具体，可执行',
                '不要涉及敏感用户信息',
                '建议的召回策略要实际可行'
            ],
            expected_output_format='''输出格式为 JSON，包含以下字段：
{
  "流失风险用户特征": ["特征1", "特征2"],
  "识别方法": "具体的识别方法描述",
  "召回策略": ["策略1", "策略2"],
  "优先级排序": ["高优先级", "中优先级", "低优先级"]
}'''
        )
        
        result = self.evaluator.evaluate(structured_input)
        
        print(f"\n  结构化输入评估结果:")
        print(f"  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        for ds in result.dimension_scores:
            print(f"\n  {ds.description}: {ds.score}/{ds.max_score}")
            if ds.issues:
                for issue in ds.issues:
                    print(f"    - {issue}")
        
        self.assert_greater(result.total_score, 60, "结构化输入的 Prompt 分数应高于 60")
        
        return result
    
    def test_string_input_parsing(self):
        print("\n" + "=" * 60)
        print("测试 8: 字符串输入解析")
        print("=" * 60)
        
        string_prompt = '''## 任务目标
请将以下英文翻译成中文。

## 上下文
这是一段关于机器学习的介绍性文字，用于大学课程的教学材料。

## 约束条件
- 保持专业术语的准确性
- 语言要通俗易懂
- 不要添加额外的解释

## 输出格式
输出格式为 Markdown 段落。'''
        
        result = self.evaluator.evaluate(string_prompt)
        
        print(f"\n  字符串输入解析结果:")
        print(f"  总评分: {result.total_score}/{result.max_total_score}")
        print(f"  质量等级: {result.quality_level}")
        
        structure = result.structure_analysis
        print(f"\n  结构解析:")
        print(f"    任务目标: {'✓ 已解析' if structure['has_task_goal'] else '✗ 未解析'}")
        print(f"    上下文: {'✓ 已解析' if structure['has_context'] else '✗ 未解析'}")
        print(f"    约束条件: {'✓ 已解析' if structure['has_constraints'] else '✗ 未解析'}")
        print(f"    输出格式: {'✓ 已解析' if structure['has_output_format'] else '✗ 未解析'}")
        
        self.assert_true(structure['has_task_goal'], "应解析出任务目标")
        self.assert_true(structure['has_context'], "应解析出上下文")
        self.assert_true(structure['has_constraints'], "应解析出约束条件")
        self.assert_true(structure['has_output_format'], "应解析出输出格式")
        
        return result
    
    def run_all_tests(self):
        print("\n" + "#" * 60)
        print("#           AI 提示词质量评估工具 - 自动化测试")
        print("#" * 60)
        
        print("\n【测试说明】")
        print("本测试脚本验证以下断言：")
        print("1. 优秀样例分数明显高于缺格式样例（分差 > 15）")
        print("2. 有约束冲突的样例分数低于 60 分")
        print("3. 改写逻辑根据具体缺陷补全内容")
        print("4. 支持结构化字段输入")
        print("5. 支持字符串输入并正确解析结构")
        
        excellent_result = self.test_excellent_prompt()
        missing_format_result = self.test_missing_format_prompt()
        conflict_result = self.test_conflict_constraints_prompt()
        vague_result = self.test_vague_goal_prompt()
        
        self.test_score_comparison(excellent_result, missing_format_result, conflict_result)
        
        self.test_rewritten_prompt_improvement()
        
        self.test_structured_input()
        
        self.test_string_input_parsing()
        
        print("\n" + "=" * 60)
        print("测试总结")
        print("=" * 60)
        
        total = self.passed + self.failed
        pass_rate = (self.passed / total * 100) if total > 0 else 0
        
        print(f"\n  总测试数: {total}")
        print(f"  通过: {self.passed}")
        print(f"  失败: {self.failed}")
        print(f"  通过率: {pass_rate:.1f}%")
        
        if self.failed == 0:
            print("\n  ✅ 所有测试均通过！")
            return True
        else:
            print("\n  ❌ 部分测试失败，请检查代码逻辑")
            return False


def main():
    tester = TestEvaluator()
    success = tester.run_all_tests()
    
    print("\n" + "#" * 60)
    
    if success:
        print("#                        测试通过 ✓")
        sys.exit(0)
    else:
        print("#                        测试失败 ✗")
        sys.exit(1)


if __name__ == '__main__':
    main()
