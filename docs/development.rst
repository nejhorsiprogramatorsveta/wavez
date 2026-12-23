Development
===========

Branches
--------

* ``main`` contains released versions only.
* ``dev`` is the working branch. Fixes and new features go here.

Setup
-----

.. code-block:: bash

   git clone https://github.com/nejhorsiprogramatorsveta/wavez.git
   cd wavez
   git switch dev
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev,docs]"

With ``-e`` the changes in the source code take effect immediately, without reinstalling.

Tests and documentation
-----------------------

.. code-block:: bash

   pytest                                            # tests and examples in docstrings
   ruff check .                                      # code style
   sphinx-build -W docs docs/_build/html             # documentation

``tests/data/reference.npz`` contains results of the original scripts from which the package was
created. The package must keep reproducing them.

Releasing a version
-------------------

1. On ``dev``, change ``version`` in ``pyproject.toml`` and describe the changes in
   ``CHANGELOG.md``.
2. Open a pull request from ``dev`` to ``main`` on GitHub and merge it when the tests pass.
3. Optional rehearsal: run the workflow *Publish* manually from ``main`` on the *Actions* page. It
   uploads the package to TestPyPI only.
4. Tag the commit; the tag starts the upload to PyPI:

.. code-block:: bash

   git switch main
   git pull
   git tag v0.1.0
   git push origin v0.1.0

A version uploaded to PyPI can never be replaced. A mistake is fixed by releasing the next version.
