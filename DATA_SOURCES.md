# Event log sources and preprocessing

DeepVAG uses six third-party event logs. The [MIT License](LICENSE) applies to the original DeepVAG software and its documentation. The event logs and their converted copies remain subject to the applicable upstream terms.

## Original datasets and experiment inputs

The DOI links identify the original records at 4TU.ResearchData. The file names and counts refer to the prepared TXT inputs used in DeepVAG. Event counts exclude the end-of-case marker.

| Original dataset and attribution | Input file under `data/` | Cases | Events | Terms reported for the original dataset |
| --- | --- | ---: | ---: | --- |
| [Sepsis Cases – Event Log](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460), Felix Mannhardt (2016) | `Sepsis Cases-Event Log2.txt` | 1,050 | 15,214 | 4TU General Terms of Use, as reported in this [dataset card](https://huggingface.co/datasets/kondratevakate/sepsis-cases-event-log#license). |
| [BPI Challenge 2020: Domestic Declarations](https://doi.org/10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5), Boudewijn van Dongen (2020) | `DomesticDeclarations.txt` | 10,500 | 56,437 | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), as listed in the original record. |
| [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f), Boudewijn van Dongen (2012) | `BPIC_Challenge_2012.extract.complete.txt` | 13,087 | 164,506 | 4TU General Terms of Use, as reported in this [dataset documentation](https://huggingface.co/Polifemus/prefix-next-activity). |
| [Road Traffic Fine Management Process](https://doi.org/10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5), Massimiliano de Leoni and Felix Mannhardt (2015) | `Road_Traffic_Fine_Management_Process.txt` | 150,370 | 561,470 | 4TU General Terms of Use, as listed in the original record. |
| [BPI Challenge 2013, incidents](https://doi.org/10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee), Ward Steeman (2013) | `BPI_Challenge_2013_incidents.extract.txt` | 7,554 | 65,533 | Verify with the original depositor or archive before redistribution. Secondary sources report different terms. |
| [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1), Boudewijn van Dongen (2019) | `BPI_Challenge_2019.txt` | 251,734 | 1,595,923 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as reported by the [University of Salzburg event-log repository](https://frosch.cosy.sbg.ac.at/datasets/eventlogs/bpi2019/-/blob/main/README.md). |

The terms in the table concern the original datasets. Check the upstream terms and any conditions attached to a separately obtained TXT version before redistributing that version.

## Prepared TXT inputs

- Each UTF-8 text file contains one case trace per line. A trace is represented by an ordered sequence of whitespace-delimited activity labels followed by one `[EOC]` marker.
- These files represent event sequences. The TXT format omits separate fields for case IDs, timestamps, resources, and other event attributes.
- The DeepVAG loaders and the Table 1 statistics script exclude `[EOC]` from the activity sequence. Repeated activity labels within a trace are retained.
- The name and event count of the BPI 2012 input are consistent with the completion-event version described by [Evermann, Rehse, and Fettke](https://arxiv.org/abs/1612.04600). Their [companion software page](https://joerg.evermann.ca/software.html) lists prepared inputs for BPI 2012 and BPI 2013. The exact TXT download locations and byte-for-byte correspondence with that archive remain unverified.

The package does not include the original conversion scripts. The precise source-to-TXT workflow, including activity-label normalization, event-selection rules, and ordering when timestamps are tied, is undocumented. To repeat the experiments with the same inputs, use the prepared TXT files where sharing is permitted and verify the case and event counts with `python table1_log_statistics.py`. Use the DOI records above to cite the underlying datasets.
