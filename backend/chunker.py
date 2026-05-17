import ast
from typing import List, Dict

def chunk_python_file(content: str, file_path: str) -> List[Dict]:
    """Parse Python file and chunk by functions/classes"""
    chunks = []
    lines = content.split('\n')
    
    try:
        tree = ast.parse(content)
    except SyntaxError:
        # If file isn't valid Python, fall back to line-based chunking
        return chunk_by_lines(content, file_path)
    
    # Extract functions and classes
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start_line = node.lineno - 1  # 0-indexed
            end_line = node.end_lineno  # inclusive
            
            chunk_text = '\n'.join(lines[start_line:end_line])
            
            if len(chunk_text.strip()) < 20:  # skip tiny chunks
                continue
            
            chunk_name = node.name
            if isinstance(node, ast.ClassDef):
                chunk_type = "class"
            else:
                chunk_type = "function"
            
            chunks.append({
                'text': chunk_text,
                'file': file_path,
                'start_line': start_line + 1,
                'end_line': end_line,
                'type': chunk_type,
                'name': chunk_name
            })
    
    # If no functions/classes found, fall back to line-based
    if not chunks:
        return chunk_by_lines(content, file_path)
    
    return chunks

def chunk_javascript_file(content: str, file_path: str) -> List[Dict]:
    """Simple regex-based chunking for JavaScript"""
    chunks = []
    lines = content.split('\n')
    
    import re
    
    # Find function declarations
    for i, line in enumerate(lines):
        if re.search(r'(function|const|let|var)\s+\w+\s*=\s*\(|async\s+function', line):
            # Found a function, collect until closing brace
            start = i
            brace_count = 0
            in_function = False
            
            for j in range(i, min(i + 100, len(lines))):
                brace_count += lines[j].count('{') - lines[j].count('}')
                in_function = True
                
                if in_function and brace_count == 0 and j > i:
                    chunk_text = '\n'.join(lines[start:j+1])
                    if len(chunk_text.strip()) > 20:
                        chunks.append({
                            'text': chunk_text,
                            'file': file_path,
                            'start_line': start + 1,
                            'end_line': j + 1,
                            'type': 'function',
                            'name': 'function'
                        })
                    break
    
    # If no functions found, fall back to line-based
    if not chunks:
        return chunk_by_lines(content, file_path)
    
    return chunks

def chunk_by_lines(content: str, file_path: str, chunk_size: int = 50, overlap: int = 10) -> List[Dict]:
    """Fallback: chunk by fixed line count with overlap"""
    chunks = []
    lines = content.split('\n')
    
    for i in range(0, len(lines), chunk_size - overlap):
        chunk_lines = lines[i:i + chunk_size]
        chunk_text = '\n'.join(chunk_lines)
        
        if len(chunk_text.strip()) < 50:
            continue
        
        chunks.append({
            'text': chunk_text,
            'file': file_path,
            'start_line': i + 1,
            'end_line': i + len(chunk_lines),
            'type': 'code',
            'name': 'code_block'
        })
    
    return chunks

def get_chunks_for_file(content: str, file_path: str) -> List[Dict]:
    """Intelligently chunk based on file type"""
    if file_path.endswith('.py'):
        return chunk_python_file(content, file_path)
    elif file_path.endswith(('.js', '.ts', '.jsx', '.tsx')):
        return chunk_javascript_file(content, file_path)
    elif file_path.endswith(('.md', '.txt')):
        return chunk_by_lines(content, file_path, chunk_size=100)
    else:
        return chunk_by_lines(content, file_path)