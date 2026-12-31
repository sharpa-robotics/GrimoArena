# Security

## Report a vulnerability in GrimoArena

Send an email to yuman.gao@sharpa.com. **Please do not report security vulnerabilities in a public issue or pull
request.** If one is reported there by mistake, the maintainers may limit the public discussion and continue in private.

Please include:

- The version, branch or commit that contains the vulnerability
- The type of vulnerability, for example code execution, denial of service or buffer overflow
- Instructions to reproduce it, and a proof of concept if you have one
- The possible impact, including how an attacker could exploit it

The policy server has no authentication or encryption. It listens only on the local machine by default. See
[Policy server and evaluation](sharpa_policy_zoo/README.md#4-policy-server-and-evaluation) before you open it to a
network.

## Vulnerabilities in the software that GrimoArena builds on

GrimoArena builds on Isaac Lab-Arena, Isaac Lab and Isaac Sim by NVIDIA. Report a vulnerability in one of them to NVIDIA
through its [Product Security portal](https://www.nvidia.com/en-us/security).
