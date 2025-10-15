# Contributing to Fine-tuning Small VLMs with Synthetic Data

Thank you for your interest in contributing to this workshop! We welcome contributions that improve the content, code examples, and overall learning experience.

## How to Contribute

### Reporting Issues

If you find a bug, typo, or have a suggestion:

1. Check existing [Issues](https://github.com/derickgt/finetuning-small-vlms-synthetic-data/issues) for similar reports
2. If not found, create a new issue with:
   - Clear description of the problem or suggestion
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment details (AWS region, Python version, etc.)

### Submitting Changes

1. **Fork the repository**
   ```bash
   git clone https://github.com/your-username/finetuning-small-vlms-synthetic-data.git
   cd finetuning-small-vlms-synthetic-data
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the existing code style and conventions
   - Add comments for complex logic
   - Update documentation if needed

4. **Test your changes**
   - Verify code runs without errors
   - Test with sample data if applicable
   - Check that all existing tests still pass

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Description of your changes"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Create a Pull Request**
   - Provide a clear description of the changes
   - Reference any related issues
   - Explain the motivation behind the changes

## Code Guidelines

### Python Code

- Follow PEP 8 style guidelines
- Use type hints where appropriate
- Keep functions focused and modular
- Add docstrings for all functions and classes

```python
def process_image(image_path: str, size: tuple = (224, 224)) -> Image:
    """
    Process and resize an image.
    
    Args:
        image_path: Path to the image file
        size: Target size as (width, height)
        
    Returns:
        Processed PIL Image object
    """
    # Implementation here
```

### Documentation

- Use clear, concise language
- Include code examples where helpful
- Keep markdown formatting consistent
- Test all commands and code snippets

### Module Structure

When adding new modules:

1. Create a module directory under `modules/`
2. Add corresponding code examples under `code-examples/`
3. Update the main README.md with module links
4. Include a README in the module if needed

## Development Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install development tools**
   ```bash
   pip install black flake8 pytest
   ```

3. **Format code**
   ```bash
   black code-examples/
   ```

4. **Lint code**
   ```bash
   flake8 code-examples/
   ```

## AWS Considerations

When contributing code that uses AWS services:

- **Never commit AWS credentials** or account IDs
- Use placeholders like `{ACCOUNT_ID}` or `{REGION}`
- Test with minimal AWS resources to avoid costs
- Document any required IAM permissions
- Clean up resources after testing

## Module Guidelines

### Code Examples

- Should be self-contained and runnable
- Include error handling
- Add logging for debugging
- Document prerequisites clearly

### Sample Data

- Keep sample datasets small (<10MB)
- Use representative examples
- Include proper licenses/attributions
- Document data format and structure

## Testing

Before submitting:

1. **Syntax check**
   ```bash
   python -m py_compile code-examples/**/*.py
   ```

2. **Run validation**
   ```bash
   python code-examples/module_1/setup_validation.py
   ```

3. **Test imports**
   Ensure all required packages are in `requirements.txt`

## Documentation Standards

### Markdown Files

- Use proper heading hierarchy
- Include table of contents for long documents
- Add code syntax highlighting
- Test all links

### Code Comments

- Explain "why" not "what"
- Keep comments up-to-date with code
- Use TODO/FIXME markers for future work

## Community

- Be respectful and constructive
- Help others in discussions
- Share your use cases and experiences
- Provide feedback on proposed changes

## Questions?

If you have questions about contributing:

1. Check the [FAQ](docs/FAQ.md)
2. Review existing [Issues](https://github.com/derickgt/finetuning-small-vlms-synthetic-data/issues) and [Discussions](https://github.com/derickgt/finetuning-small-vlms-synthetic-data/discussions)
3. Create a new issue or discussion if you need help

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (see [LICENSE](LICENSE)).

---

Thank you for helping improve this workshop! 🚀
