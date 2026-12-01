# Production Incident Response Procedure

Owner: Site Reliability Engineering.

## Severity levels
SEV1 means a full outage of a customer-facing service or confirmed data loss. SEV2 means major degradation affecting many customers. SEV3 means minor degradation with a workaround. SEV4 covers cosmetic issues.

## Declaring an incident
Anyone may declare an incident in the #incidents channel using the /incident command. The on-call engineer must acknowledge a SEV1 or SEV2 page within 5 minutes.

## Roles
Every SEV1 and SEV2 incident has an Incident Commander, who coordinates the response, and a Communications Lead, who updates the status page and internal stakeholders. The Incident Commander should not also be debugging the problem.

## Customer communication
For SEV1 incidents, the status page must be updated within 15 minutes of declaration and then at least every 30 minutes until resolution.

## Post-incident review
A blameless post-incident review is required for every SEV1 and SEV2 incident. The written review must be published within 5 working days, and action items must have named owners and due dates.

## On-call compensation
Engineers on the on-call rota receive an on-call allowance of USD 150 per week, plus time off in lieu for any incident work outside working hours longer than 2 hours.
