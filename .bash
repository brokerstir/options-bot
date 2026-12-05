MY_IP=$(curl -s https://checkip.amazonaws.com)/32
aws ec2 authorize-security-group-ingress --group-id sg-078cb4e683c31fb5e --protocol tcp --port 22 --cidr $MY_IP --region us-east-1 2>/dev/null
EC2_IP=$(aws ec2 describe-instances --instance-ids i-02acf65847e6a6eb8 --region us-east-1 --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
ssh -i ~/.ssh/tradier-bullput-key.pem ubuntu@$EC2_IP "tail -f ~/options_bot/bot.log"