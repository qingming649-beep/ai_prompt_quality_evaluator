import difflib
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass


@dataclass
class DiffResult:
    additions: List[str]
    deletions: List[str]
    modifications: List[Tuple[str, str]]
    similarity_score: float
    detailed_diff: List[Dict[str, Any]]


class PromptDiffer:
    def __init__(self):
        self.section_headers = [
            '## 任务目标',
            '## 上下文', 
            '## 约束条件',
            '## 输出格式'
        ]
    
    def compare(self, original: str, rewritten: str) -> DiffResult:
        original_lines = self._preprocess_lines(original)
        rewritten_lines = self._preprocess_lines(rewritten)
        
        matcher = difflib.SequenceMatcher(None, original_lines, rewritten_lines)
        similarity_score = round(matcher.ratio() * 100, 1)
        
        additions = []
        deletions = []
        modifications = []
        detailed_diff = []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                original_segment = '\n'.join(original_lines[i1:i2])
                rewritten_segment = '\n'.join(rewritten_lines[j1:j2])
                modifications.append((original_segment, rewritten_segment))
                detailed_diff.append({
                    'type': 'modification',
                    'original': original_segment,
                    'rewritten': rewritten_segment,
                    'original_start': i1,
                    'original_end': i2,
                    'rewritten_start': j1,
                    'rewritten_end': j2
                })
            elif tag == 'delete':
                deleted = '\n'.join(original_lines[i1:i2])
                deletions.append(deleted)
                detailed_diff.append({
                    'type': 'deletion',
                    'content': deleted,
                    'start': i1,
                    'end': i2
                })
            elif tag == 'insert':
                added = '\n'.join(rewritten_lines[j1:j2])
                additions.append(added)
                detailed_diff.append({
                    'type': 'addition',
                    'content': added,
                    'start': j1,
                    'end': j2
                })
            elif tag == 'equal':
                content = '\n'.join(original_lines[i1:i2])
                detailed_diff.append({
                    'type': 'equal',
                    'content': content,
                    'original_start': i1,
                    'original_end': i2,
                    'rewritten_start': j1,
                    'rewritten_end': j2
                })
        
        return DiffResult(
            additions=additions,
            deletions=deletions,
            modifications=modifications,
            similarity_score=similarity_score,
            detailed_diff=detailed_diff
        )
    
    def compare_by_sections(self, original: str, rewritten: str) -> Dict[str, Dict[str, Any]]:
        original_sections = self._extract_sections(original)
        rewritten_sections = self._extract_sections(rewritten)
        
        all_sections = set(list(original_sections.keys()) + list(rewritten_sections.keys()))
        
        section_comparison = {}
        
        for section in all_sections:
            original_content = original_sections.get(section, '')
            rewritten_content = rewritten_sections.get(section, '')
            
            if original_content == rewritten_content:
                section_comparison[section] = {
                    'status': 'unchanged',
                    'original': original_content,
                    'rewritten': rewritten_content,
                    'similarity': 100.0
                }
            elif not original_content:
                section_comparison[section] = {
                    'status': 'added',
                    'original': '',
                    'rewritten': rewritten_content,
                    'similarity': 0.0
                }
            elif not rewritten_content:
                section_comparison[section] = {
                    'status': 'removed',
                    'original': original_content,
                    'rewritten': '',
                    'similarity': 0.0
                }
            else:
                matcher = difflib.SequenceMatcher(None, original_content, rewritten_content)
                similarity = round(matcher.ratio() * 100, 1)
                
                section_comparison[section] = {
                    'status': 'modified',
                    'original': original_content,
                    'rewritten': rewritten_content,
                    'similarity': similarity,
                    'changes': self._get_section_changes(original_content, rewritten_content)
                }
        
        return section_comparison
    
    def format_diff_output(self, diff_result: DiffResult, format_type: str = 'text') -> str:
        if format_type == 'text':
            return self._format_as_text(diff_result)
        elif format_type == 'markdown':
            return self._format_as_markdown(diff_result)
        elif format_type == 'unified':
            return self._format_as_unified(diff_result)
        else:
            return self._format_as_text(diff_result)
    
    def _format_as_text(self, diff_result: DiffResult) -> str:
        output = []
        
        output.append(f"=== 相似度评分: {diff_result.similarity_score}% ===")
        output.append("")
        
        if diff_result.additions:
            output.append("--- 新增内容 ---")
            for addition in diff_result.additions:
                for line in addition.split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            output.append("")
        
        if diff_result.deletions:
            output.append("--- 删除内容 ---")
            for deletion in diff_result.deletions:
                for line in deletion.split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
            output.append("")
        
        if diff_result.modifications:
            output.append("--- 修改内容 ---")
            for original, rewritten in diff_result.modifications:
                output.append("原内容:")
                for line in original.split('\n'):
                    if line.strip():
                        output.append(f"  - {line}")
                output.append("修改为:")
                for line in rewritten.split('\n'):
                    if line.strip():
                        output.append(f"  + {line}")
                output.append("")
        
        return "\n".join(output)
    
    def _format_as_markdown(self, diff_result: DiffResult) -> str:
        output = []
        
        output.append(f"# Prompt 差异对比")
        output.append(f"")
        output.append(f"**相似度评分**: {diff_result.similarity_score}%")
        output.append(f"")
        
        if diff_result.additions:
            output.append("## 新增内容")
            output.append("")
            output.append("```diff")
            for addition in diff_result.additions:
                for line in addition.split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            output.append("```")
            output.append("")
        
        if diff_result.deletions:
            output.append("## 删除内容")
            output.append("")
            output.append("```diff")
            for deletion in diff_result.deletions:
                for line in deletion.split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
            output.append("```")
            output.append("")
        
        if diff_result.modifications:
            output.append("## 修改内容")
            output.append("")
            for original, rewritten in diff_result.modifications:
                output.append("### 原内容")
                output.append("")
                output.append("```text")
                for line in original.split('\n'):
                    if line.strip():
                        output.append(line)
                output.append("```")
                output.append("")
                output.append("### 修改为")
                output.append("")
                output.append("```text")
                for line in rewritten.split('\n'):
                    if line.strip():
                        output.append(line)
                output.append("```")
                output.append("")
        
        return "\n".join(output)
    
    def _format_as_unified(self, diff_result: DiffResult) -> str:
        output = []
        
        output.append("--- original")
        output.append("+++ rewritten")
        output.append(f"@@ 相似度: {diff_result.similarity_score}% @@")
        
        for diff in diff_result.detailed_diff:
            if diff['type'] == 'deletion':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
            elif diff['type'] == 'addition':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            elif diff['type'] == 'modification':
                for line in diff['original'].split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
                for line in diff['rewritten'].split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            elif diff['type'] == 'equal':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"  {line}")
        
        return "\n".join(output)
    
    def _preprocess_lines(self, text: str) -> List[str]:
        lines = text.split('\n')
        return [line.rstrip() for line in lines if line is not None]
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        sections = {}
        current_section = None
        current_content = []
        
        lines = text.split('\n')
        
        for line in lines:
            is_section_header = False
            
            for header in self.section_headers:
                if line.strip().startswith(header):
                    if current_section:
                        sections[current_section] = '\n'.join(current_content).strip()
                    
                    current_section = header
                    current_content = []
                    is_section_header = True
                    break
            
            if not is_section_header and current_section:
                current_content.append(line)
        
        if current_section and current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def _get_section_changes(self, original: str, rewritten: str) -> Dict[str, List[str]]:
        original_lines = set(original.split('\n'))
        rewritten_lines = set(rewritten.split('\n'))
        
        return {
            'added': list(rewritten_lines - original_lines),
            'removed': list(original_lines - rewritten_lines),
            'common': list(original_lines & rewritten_lines)
        }
    
    def generate_visual_diff(self, original: str, rewritten: str) -> str:
        diff_result = self.compare(original, rewritten)
        
        output = []
        output.append("=" * 60)
        output.append("           PROMPT 差异对比报告")
        output.append("=" * 60)
        output.append("")
        output.append(f"【相似度评分】 {diff_result.similarity_score}%")
        output.append("")
        output.append("-" * 60)
        output.append("")
        
        for diff in diff_result.detailed_diff:
            if diff['type'] == 'equal':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"  {line}")
            elif diff['type'] == 'addition':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            elif diff['type'] == 'deletion':
                for line in diff['content'].split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
            elif diff['type'] == 'modification':
                output.append("【修改前】")
                for line in diff['original'].split('\n'):
                    if line.strip():
                        output.append(f"- {line}")
                output.append("【修改后】")
                for line in diff['rewritten'].split('\n'):
                    if line.strip():
                        output.append(f"+ {line}")
            
            output.append("")
        
        output.append("-" * 60)
        output.append("")
        output.append("【统计信息】")
        output.append(f"- 新增内容块: {len(diff_result.additions)}")
        output.append(f"- 删除内容块: {len(diff_result.deletions)}")
        output.append(f"- 修改内容块: {len(diff_result.modifications)}")
        output.append("")
        output.append("=" * 60)
        
        return "\n".join(output)
