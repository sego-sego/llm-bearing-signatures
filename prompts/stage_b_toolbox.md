# Stage B, toolbox variant (rules JSON -> Python module using dsp_toolbox)

Same task, interface and requirements as prompts/stage_b_compile.md. The only difference: the
compiler may import the neutral module `dsp_toolbox`, whose API (signatures and docstrings,
generated from src/dsp_toolbox.py in alphabetical order) is appended by the harness. The
toolbox implements generic operations correctly, including ones that serve competing
strategies, so that the result depends on which operations the rules prescribe rather than
on how well the compiler implements them.

## USER_SUFFIX

You may import the module `dsp_toolbox` (e.g. `import dsp_toolbox as tb`) in addition to
numpy, scipy and math. Its functions are correct and tested; prefer them over writing the same
operation yourself. Use exactly the operations the rules prescribe: the toolbox offers
alternatives (e.g. different ways to choose or not to choose a frequency band), and choosing
among them is the job of the rules, not yours. If a rule calls for an operation the toolbox
does not offer, implement it with numpy/scipy.

dsp_toolbox API:
{TOOLBOX_API}
