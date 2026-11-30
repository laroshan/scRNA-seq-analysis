# Third-party code

`scripts/third_party/moussa_lab.py` contains functions copied unchanged from the Moussa Lab's benchmark:

- **Repository:** https://github.com/moussa-lab/BenchmarkingPCA-RP
- **File:** `code_updated_journal_version.py`
- **Commit:** `e6d0f920076f045ec198c267202f5771688f9871`
- **What was copied:** `MatchingSparseRandomProjection`, `SphericalKMeans`, `dunn_index`, `gap_statistic`, `calculate_accuracy` and `cluster_and_evaluate`
- **Paper:** Abdelnaby & Moussa, *J. Comput. Biol.* 33:660–679 (2026), doi:10.1177/15578666261436821

`scripts/check_third_party.py` confirms that the copies are identical to the lab's file.

They are used under the lab's MIT licence:

```
MIT License

Copyright (c) 2024 moussa-lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
